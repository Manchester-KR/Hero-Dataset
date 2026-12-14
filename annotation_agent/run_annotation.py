"""Run the current English annotation rules with question-only inputs."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import re
from corpus import Corpus, DATA, INDEX, sha, fingerprint

ROOT = Path(__file__).resolve().parent
ASSISTANT = ROOT
INPUT_FIELDS = ('question_id', 'question', 'domain')
MODEL = os.environ.get('ANNOTATION_MODEL', 'gpt-6.1-sol')
EFFORT = os.environ.get('ANNOTATION_EFFORT', 'ultra')
SOURCE_TEMPLATE = ROOT / 'annotation_prompt_en.txt'
SOURCE_SCHEMA = ROOT / 'annotation_output.schema.json'
TEMPLATE = SOURCE_TEMPLATE
SCHEMA = SOURCE_SCHEMA
CODE_FILES = ('run_annotation.py', 'corpus.py', 'corpus_mcp.py',
              'annotation_prompt_en.txt', 'annotation_output.schema.json')


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + '.tmp')
    with pending.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2); stream.write('\n')
        stream.flush(); os.fsync(stream.fileno())
    os.replace(pending, path)


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def check_shape(value, schema, path='result'):
    types = {'object': dict, 'array': list, 'string': str, 'boolean': bool, 'integer': int}
    if type(value) is not types[schema['type']]:
        raise ValueError(f'{path}: wrong type')
    if 'enum' in schema and value not in schema['enum']:
        raise ValueError(f'{path}: invalid enum')
    if schema['type'] == 'object':
        if set(schema['required']) - set(value) or set(value) - set(schema['properties']):
            raise ValueError(f'{path}: missing or extra fields')
        for key, sub in schema['properties'].items():
            check_shape(value[key], sub, path + '.' + key)
    elif schema['type'] == 'array':
        for i, item in enumerate(value):
            check_shape(item, schema['items'], f'{path}[{i}]')


def utc():
    return datetime.now(timezone.utc).isoformat()


def input_for(question):
    """Project source records onto the only fields the model may receive."""
    if not isinstance(question, dict):
        raise ValueError('Each question must be an object')
    if any(type(question.get(key)) is not str or not question[key].strip() for key in INPUT_FIELDS):
        raise ValueError('question_id, question, and domain must be nonempty strings')
    result = {key: question[key] for key in INPUT_FIELDS}
    if not result['question_id'].isascii() or not result['question_id'].isdigit():
        raise ValueError('Question IDs must be numeric strings')
    return result


def load_questions(path):
    path = Path(path)
    text = path.read_text(encoding='utf-8')
    rows = ([json.loads(line) for line in text.splitlines() if line.strip()]
            if path.suffix == '.jsonl' else json.loads(text))
    if not isinstance(rows, list) or not rows:
        raise ValueError('Provide a nonempty JSON array or JSONL list of questions')
    selected = [input_for(row) for row in rows]
    if len({row['question_id'] for row in selected}) != len(selected):
        raise ValueError('Question IDs must be unique')
    return selected


def prompt_for(question):
    return TEMPLATE.read_text(encoding='utf-8').replace(
        '{{INPUT_JSON}}', json.dumps(input_for(question), ensure_ascii=False, indent=2))


def validate_annotation(annotation, question, corpus, trace):
    check_shape(annotation, load_json(SCHEMA))
    if annotation['question_id'] != question['question_id']:
        raise ValueError('Result belongs to another question')
    if not annotation['reason'].strip() or not annotation['question'].strip():
        raise ValueError('Decision reason and question text must be nonempty')
    if annotation['question'] != question['question']:
        raise ValueError('Output question must match the input exactly')
    covered = set()
    for event in trace:
        if event['tool'] == 'search_corpus' and not event['is_error']:
            source = event['arguments'].get('source', 'all')
            covered.update(['kb', 'table', 'info'] if source == 'all' else [source])
    if covered != {'kb', 'table', 'info'}:
        raise ValueError('Related search must check all three source types')
    if Counter(row['source'] for row in annotation['search_review']) != {'kb': 1, 'table': 1, 'info': 1}:
        raise ValueError('Search review must report each source exactly once')
    if any(not row['summary'].strip() for row in annotation['search_review']):
        raise ValueError('Every source needs a search review summary')
    conflicts = any(row['conflict_found'] for row in annotation['search_review'])
    decision, reason_code = annotation['decision'], annotation['reason_code']
    expected_reason = {'retain': 'valid', 'review': 'insufficient_evidence',
                       'discard': 'evidence_conflict'}[decision]
    if reason_code != expected_reason or conflicts != (decision == 'discard'):
        raise ValueError('Sample decision, reason code, and conflict flags disagree')
    read_results = {}
    for event in trace:
        if event['tool'] == 'read_evidence' and not event['is_error']:
            read_results[event['arguments']['ref']] = event['result']
    refs = [entry['ref'] for entry in annotation['evidence']]
    if len(set(refs)) != len(refs) or set(refs) - set(read_results):
        raise ValueError('Evidence must be unique and successfully read before citation')
    if any(not entry['support'].strip() for entry in annotation['evidence']):
        raise ValueError('Each cited evidence unit requires a support explanation')
    if reason_code == 'evidence_conflict' and not refs:
        raise ValueError('Evidence conflict must cite its evidence')
    hydrated = []
    for entry in annotation['evidence']:
        actual = corpus.read_evidence(entry['ref'])
        if read_results[entry['ref']] != actual:
            raise ValueError('Trace evidence differs from exact current corpus readback')
        hydrated.append({**entry, **actual})
    answer_keys = [' '.join(answer.split()).casefold() for answer in annotation['answers']]
    if any(not key for key in answer_keys) or len(set(answer_keys)) != len(answer_keys):
        raise ValueError('Final answers must be unique nonempty text strings')
    covered_answers = set()
    for branch in annotation['proof_branches']:
        targets = branch['answer_indices']
        if len(set(targets)) != len(targets) or any(i < 0 or i >= len(answer_keys) for i in targets):
            raise ValueError('Proof answer indices must be unique and in range')
        if decision == 'retain' and not targets:
            raise ValueError('Retained proof branches must establish at least one answer')
        covered_answers.update(targets)
        if not branch['steps']:
            raise ValueError('Proof branch has no steps')
        step_ids = [step['step_id'] for step in branch['steps']]
        if any(not step_id.strip() for step_id in step_ids) or len(set(step_ids)) != len(step_ids):
            raise ValueError('Proof step IDs must be nonempty and unique within a branch')
        for step in branch['steps']:
            if not step['fact'].strip() or not step['or_options']:
                raise ValueError('Proof step requires a fact and sufficient options')
            for option in step['or_options']:
                if not option or set(option) - set(refs):
                    raise ValueError('Proof references missing evidence or an empty option')
    if covered_answers != set(range(len(answer_keys))):
        raise ValueError('Every final answer needs a supporting proof branch')
    if decision == 'retain' and (not answer_keys or not hydrated):
        raise ValueError('Retain requires a supported final answer')
    return {**annotation, 'evidence': hydrated}

def invoke(prompt, attempt, timeout, codex, model, *, data=DATA, index=INDEX, schema=None):
    assert model == MODEL
    server = '{command=' + json.dumps(sys.executable) + ',args=' + json.dumps([
        str(ASSISTANT / 'corpus_mcp.py'), '--data', str(data), '--index', str(index),
        '--trace', str(attempt / 'tools.jsonl')]) + ',required=true}'
    # Ultra delegation requires a persisted parent rollout, so sessions are not ephemeral.
    command = [codex, 'exec', '--skip-git-repo-check', '--ignore-user-config',
               '--sandbox', 'read-only', '--json', '--color', 'never', '-C', str(attempt / 'workspace'),
               '--model', MODEL, '-c', 'model_reasoning_effort=' + json.dumps(EFFORT),
               '--enable', 'multi_agent', '-c', 'approval_policy="never"',
               '-c', 'web_search="disabled"', '-c', 'project_doc_max_bytes=0',
               '-c', 'mcp_servers.corpus=' + server,
               '--output-schema', str(schema or SCHEMA), '-o', str(attempt / 'response.json')]
    for feature in ('shell_tool', 'unified_exec', 'apps', 'plugins', 'browser_use',
                    'computer_use', 'view_image', 'image_generation', 'skill_search'):
        command += ['--disable', feature]
    command += ['-c', 'features.skip_host_skill_discovery=true', '-']
    atomic_json(attempt / 'command.json', command)
    atomic_json(attempt / 'model_config.json', {
        'model': MODEL, 'reasoning_effort': EFFORT, 'multi_agent': True,
        'user_config_ignored': True, 'external_search': False})
    started = time.perf_counter()
    error = None
    try:
        with (attempt / 'events.jsonl').open('w') as stdout, (attempt / 'stderr.log').open('w') as stderr:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr,
                                       text=True, start_new_session=True)
            try:
                process.communicate(prompt, timeout=timeout)
            except BaseException:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                raise
        if process.returncode:
            raise RuntimeError(f'Codex exited with {process.returncode}; see attempt stderr and events')
        if not (attempt / 'response.json').is_file():
            raise RuntimeError('Codex produced no structured response')
    except BaseException as exc:
        error = {'type': type(exc).__name__, 'message': str(exc)}
        raise
    finally:
        atomic_json(attempt / 'timing.json', {
            'finished_at': utc(), 'elapsed_seconds': time.perf_counter() - started,
            'prompt_characters': len(prompt), 'error': error})


def run_one(question, directory, corpus, timeout=600, codex='codex', model=None, invoke=invoke, *,
            project=input_for, render=prompt_for, validate=validate_annotation):
    qid = question['question_id']
    if not re.fullmatch(r'\d+', qid):
        raise ValueError('Question ID must be a numeric string')
    completed, failed = directory / 'completed' / (qid + '.json'), directory / 'execution_failed' / (qid + '.json')
    if completed.exists():
        return load_json(completed)
    if failed.exists():
        return load_json(failed)
    for number in range(1, 5):
        attempt = directory / 'attempts' / qid / str(number)
        try:
            if not attempt.exists():
                (attempt / 'workspace').mkdir(parents=True)
                atomic_json(attempt / 'input.json', project(question))
                prompt = render(question)
                (attempt / 'prompt.txt').write_text(prompt, encoding='utf-8')
                invoke(prompt, attempt, timeout, codex, model)
            result = load_json(attempt / 'response.json')
            trace = [json.loads(line) for line in (attempt / 'tools.jsonl').read_text(encoding='utf-8').splitlines()]
            validated = validate(result, question, corpus, trace)
            record = {'execution_status': 'completed', 'question_id': qid, 'attempts_used': number,
                      'input': project(question), 'annotation': validated, 'attempt_path': str(attempt)}
            atomic_json(completed, record)
            return record
        except Exception as error:
            attempt.mkdir(parents=True, exist_ok=True)
            atomic_json(attempt / 'failure.json', {'attempt': number, 'error_type': type(error).__name__, 'error': str(error)})
            print(json.dumps({'question_id': qid, 'attempt': number, 'status': 'attempt_failed', 'error': str(error)}), flush=True)
    record = {'execution_status': 'execution_failed', 'question_id': qid, 'attempts_used': 4,
              'input': project(question), 'failure_path': str(directory / 'attempts' / qid)}
    atomic_json(failed, record)
    return record


def prepare_run(selected, directory):
    selected = [input_for(row) for row in selected]
    if not selected or len({q['question_id'] for q in selected}) != len(selected):
        raise ValueError('A run needs unique question IDs')
    config = {'input_fields': list(INPUT_FIELDS), 'model': MODEL, 'reasoning_effort': EFFORT,
              'code_hashes': {name: sha(ROOT / name) for name in CODE_FILES},
              'corpus_snapshot': fingerprint(DATA)}
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / 'run.json'
    if manifest.exists():
        saved = load_json(manifest)
        if saved['config'] != config or load_json(directory / 'inputs.json') != selected:
            raise ValueError('Inputs or runtime changed; use a new output directory')
    else:
        if any(p.name != '.lock' for p in directory.iterdir()):
            raise ValueError('Use a new output directory; existing files will not be overwritten')
        atomic_json(directory / 'inputs.json', selected)
        (directory / 'prompt_template_en.txt').write_bytes(SOURCE_TEMPLATE.read_bytes())
        (directory / 'annotation_output.schema.json').write_bytes(SOURCE_SCHEMA.read_bytes())
        atomic_json(manifest, {'created_at': utc(), 'config': config,
                                     'selected_ids': [q['question_id'] for q in selected]})
    for name, source_path in [('prompt_template_en.txt', SOURCE_TEMPLATE),
                              ('annotation_output.schema.json', SOURCE_SCHEMA)]:
        if (directory / name).read_bytes() != source_path.read_bytes():
            raise ValueError('Run snapshots changed; use a new output directory')
    return config


def main():
    global TEMPLATE, SCHEMA
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--questions', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--timeout', type=int, default=1800)
    args = parser.parse_args()
    if not 1 <= args.workers <= 32 or args.timeout <= 0:
        parser.error('workers must be 1..32 and timeout must be positive')
    args.out = args.out.resolve()
    if not args.out.resolve().is_relative_to(ROOT / 'runs'):
        parser.error('Output must be inside annotation_agent/runs')
    selected = load_questions(args.questions)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / '.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = prepare_run(selected, args.out)
        if args.prepare_only:
            print(json.dumps({'status': 'prepared', 'selected': len(selected),
                              'input_fields': list(INPUT_FIELDS), 'model_calls': 0}))
            return
        codex = shutil.which('codex')
        if not codex:
            raise RuntimeError('Codex CLI unavailable')
        TEMPLATE = args.out / 'prompt_template_en.txt'
        SCHEMA = args.out / 'annotation_output.schema.json'
        expected = {q['question_id']: q for q in selected}
        results = {}
        for category in ('completed', 'execution_failed'):
            for path in (args.out / category).glob('*.json'):
                result = load_json(path)
                qid = result['question_id']
                if (qid not in expected or qid in results or result['input'] != expected[qid]
                        or result['execution_status'] != category):
                    raise ValueError('Saved results do not match this run')
                results[qid] = result

        def summary(status):
            done = [r for r in results.values() if r['execution_status'] == 'completed']
            value = {'status': status, 'selected': len(selected), 'completed': len(done),
                     'execution_failed': sum(r['execution_status'] == 'execution_failed' for r in results.values()),
                     'decisions': dict(Counter(r['annotation']['decision'] for r in done)),
                     'human_quality_review': 'not_performed'}
            atomic_json(args.out / 'summary.json', value)
            print(json.dumps(value), flush=True)

        def work(question):
            if any(sha(ROOT / name) != digest for name, digest in config['code_hashes'].items()):
                raise ValueError('Runtime changed during the run; use a new output directory')
            corpus = Corpus()
            try:
                return run_one(question, args.out, corpus, timeout=args.timeout,
                                      codex=codex, model=MODEL, invoke=invoke)
            finally:
                corpus.close()

        pending = [q for q in selected if q['question_id'] not in results]
        try:
            summary('running')
            if pending:
                first = work(pending.pop(0))
                results[first['question_id']] = first
                summary('running')
                if first['execution_status'] != 'completed':
                    raise RuntimeError('First request failed; remaining requests were not dispatched')
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for future in as_completed([pool.submit(work, q) for q in pending]):
                    result = future.result()
                    results[result['question_id']] = result
                    summary('running')
        except BaseException:
            summary('interrupted')
            raise
        summary('finished_with_failures' if any(r['execution_status'] != 'completed'
                                               for r in results.values()) else 'completed')


if __name__ == '__main__':
    main()

"""Exercise the real MCP tools and validator with a scripted, synthetic proposal."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from corpus import Corpus, ROOT, build_index
from run_annotation import load_json, load_questions, validate_annotation


def replay():
    examples = ROOT / 'examples'
    question, = load_questions(examples / 'questions.jsonl')
    proposal = load_json(examples / 'proposal.json')
    with tempfile.TemporaryDirectory() as folder:
        data = examples / 'corpus'
        index = Path(folder) / 'demo.sqlite'
        trace = Path(folder) / 'tools.jsonl'
        build_index(data, index)
        command = [sys.executable, '-B', str(ROOT / 'corpus_mcp.py'), '--data', str(data),
                   '--index', str(index), '--trace', str(trace)]
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              text=True) as server:
            def request(method, **params):
                message = {'jsonrpc': '2.0', 'id': 1, 'method': method, 'params': params}
                print(json.dumps(message), file=server.stdin, flush=True)
                return json.loads(server.stdout.readline())['result']

            def call(name, **arguments):
                result = request('tools/call', name=name, arguments=arguments)
                if result['isError']:
                    raise ValueError(result['content'])
                return json.loads(result['content'][0]['text'])

            request('initialize', protocolVersion='2024-11-05', capabilities={},
                    clientInfo={'name': 'demo', 'version': '1'})
            hits = call('search_corpus', query='Copper Orchard', source='all')
            for hit in hits['results']:
                record = call('get_record', record_uid=hit['record_uid'])
                content = record['content']
                ref = content['row_refs'][0] if hit['source'] == 'table' else content[0]['ref']
                call('read_evidence', ref=ref)
        events = [json.loads(line) for line in trace.read_text().splitlines()]
        corpus = Corpus(data, index)
        try:
            return validate_annotation(proposal, question, corpus, events)
        finally:
            corpus.close()


if __name__ == '__main__':
    result = replay()
    print(json.dumps({'answers': result['answers'], 'proposal': result['decision'],
                      'verified_readbacks': len(result['evidence']), 'human_review': 'pending'}))

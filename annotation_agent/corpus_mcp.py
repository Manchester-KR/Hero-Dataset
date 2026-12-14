"""Minimal stdio MCP: only local corpus search, navigation, and evidence readback."""
import argparse
import json
from pathlib import Path
import sys
from corpus import Corpus, DATA, INDEX

TOOLS = [
    {'name': 'search_corpus', 'description': 'Search the designated KG, Table and InfoBox corpus using names, descriptions, relationship terms, or tool-returned entity IDs. Text terms are ANDed. Paginate relevant results; source=all covers all three types.',
     'inputSchema': {'type': 'object', 'properties': {'query': {'type': 'string'}, 'entity_id': {'type': 'string'}, 'source': {'type': 'string', 'enum': ['all', 'kb', 'table', 'info']}, 'offset': {'type': 'integer', 'minimum': 0}, 'limit': {'type': 'integer', 'minimum': 1, 'maximum': 20}}, 'additionalProperties': False}},
    {'name': 'get_record', 'description': 'Read a full storage block for navigation and discover precise refs. Inspect page/entity identity, section path, table headers, notes and InfoBox header positions before interpreting fields. A full InfoBox is navigation context, not an evidence unit. KG targets and Table rows use zero-based indices.',
     'inputSchema': {'type': 'object', 'properties': {'record_uid': {'type': 'string'}}, 'required': ['record_uid'], 'additionalProperties': False}},
    {'name': 'read_evidence', 'description': 'Read an exact evidence unit before citing it. refs: kb-record:ID#target=0; table:...#row=0 or #table=all; info:...#field=URL_ENCODED_KEY&occurrence=0. Retains all fact qualifiers, full field values, table headers and page/section context. InfoBox context.infobox_headers contains all internal header rows with original row_idx; use positions to identify the applicable section, not every header as a joint qualifier. Explain any context needed for the supported fact.',
     'inputSchema': {'type': 'object', 'properties': {'ref': {'type': 'string'}}, 'required': ['ref'], 'additionalProperties': False}}
]
for tool in TOOLS:
    tool["annotations"] = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}


def serve(corpus, trace_path):
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        method, rid = request.get('method'), request.get('id')
        if rid is None:
            continue
        try:
            if method == 'initialize':
                result = {'protocolVersion': '2024-11-05', 'capabilities': {'tools': {}},
                          'serverInfo': {'name': 'annotation-local-corpus', 'version': '1.0'}}
            elif method == 'ping':
                result = {}
            elif method == 'tools/list':
                result = {'tools': TOOLS}
            elif method == 'tools/call':
                params = request['params']; name = params['name']; args = params.get('arguments', {})
                spec = next((tool for tool in TOOLS if tool['name'] == name), None)
                if not spec or set(args) - set(spec['inputSchema']['properties']):
                    raise ValueError('Unknown tool or argument')
                try:
                    if name == 'search_corpus':
                        value = corpus.search(**args)
                    elif name == 'get_record':
                        value = corpus.get_record(**args)
                    else:
                        value = corpus.read_evidence(**args)
                    result = {'content': [{'type': 'text', 'text': json.dumps(value, ensure_ascii=False)}], 'isError': False}
                except (ValueError, TypeError, KeyError, OSError) as error:
                    value = {'error': str(error)}
                    result = {'content': [{'type': 'text', 'text': json.dumps(value)}], 'isError': True}
                with Path(trace_path).open('a', encoding='utf-8') as trace:
                    trace.write(json.dumps({'tool': name, 'arguments': args, 'result': value,
                                            'is_error': result['isError']}, ensure_ascii=False) + '\n')
                    trace.flush()
            else:
                raise ValueError('Unsupported MCP method')
            response = {'jsonrpc': '2.0', 'id': rid, 'result': result}
        except (ValueError, KeyError, TypeError) as error:
            response = {'jsonrpc': '2.0', 'id': rid, 'error': {'code': -32602, 'message': str(error)}}
        print(json.dumps(response, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--index', type=Path, default=INDEX)
    parser.add_argument('--trace', type=Path, required=True)
    args = parser.parse_args()
    corpus = Corpus(args.data, args.index)
    try:
        serve(corpus, args.trace)
    finally:
        corpus.close()

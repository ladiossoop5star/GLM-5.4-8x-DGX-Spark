#!/usr/bin/env python3
"""Small opt-in OpenAI API regression checks on the configured endpoint."""
import argparse
import json
from urllib.request import Request, urlopen


def chat(url, prompt, **kwargs):
    payload = dict(model='glm-5.4', messages=[dict(role='user', content=prompt)],
                   temperature=0, max_tokens=1024, **kwargs)
    req = Request(url.rstrip('/') + '/v1/chat/completions', json.dumps(payload).encode(),
                  {'Content-Type': 'application/json'})
    with urlopen(req, timeout=600) as response:
        return json.load(response)['choices'][0]['message']


def check(url):
    a = chat(url, 'Return only a JSON object with key total and integer value 17 + 25.',
             response_format={'type': 'json_object'})
    if json.loads(a['content']) != {'total': 42}:
        raise ValueError('JSON regression')
    print('PASS JSON')
    tool = dict(type='function', function=dict(name='lookup_order', description='Look up an order',
                parameters={'type': 'object', 'properties': {'id': {'type': 'integer'}},
                            'required': ['id']}))
    b = chat(url, '請呼叫工具查詢訂單編號 2048。', tools=[tool], tool_choice='auto')
    fn = b['tool_calls'][0]['function']
    if fn['name'] != 'lookup_order' or json.loads(fn['arguments']) != {'id': 2048}:
        raise ValueError('Tool call regression')
    print('PASS Traditional Chinese tool request')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:9527')
    check(parser.parse_args().url)

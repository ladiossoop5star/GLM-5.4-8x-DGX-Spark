#!/usr/bin/env python3
"""Reproducible synthetic cold-candidate and exact replay batches via /v1/completions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import random
import statistics
import threading
import time
from urllib.request import Request, urlopen


def read_events(response, start):
    first = last = usage = None
    gaps = []
    for raw in response:
        if not raw.startswith(b'data:'):
            continue
        data = raw[5:].strip()
        if data == b'[DONE]':
            break
        item = json.loads(data)
        if item.get('error'):
            raise ValueError(item['error'])
        usage = item.get('usage') or usage
        if any(x.get('text') for x in item.get('choices', [])):
            now = time.monotonic()
            if last is not None:
                gaps.append(now - last)
            if first is None:
                first = now
            last = now
    if not usage or first is None:
        raise ValueError('Missing final usage or empty stream')
    count = usage['completion_tokens']
    cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
    return dict(input=usage['prompt_tokens'], output=count, cached=cached,
                ttft_s=first - start, elapsed_s=last - start,
                decode_tps=(count - 1) / (last - first) if last > first else None,
                event_p50_s=statistics.median(gaps) if gaps else None,
                event_p95_s=sorted(gaps)[(95 * len(gaps) - 1) // 100] if gaps else None)


def batch(a, iteration):
    barrier = threading.Barrier(a.concurrency, timeout=180)

    def request(i):
        rng = random.Random(a.seed + i)
        tokens = [rng.randrange(1000, 16000) for _ in range(a.input)]
        payload = dict(model='glm-5.4', prompt=tokens, max_tokens=a.output,
                       ignore_eos=True, temperature=0, stream=True,
                       stream_options={'include_usage': True})
        req = Request(a.url.rstrip('/') + '/v1/completions', json.dumps(payload).encode(),
                      {'Content-Type': 'application/json'})
        barrier.wait()
        start = time.monotonic()
        with urlopen(req, timeout=a.timeout) as response:
            row = read_events(response, start)
        if row['input'] != a.input or row['output'] != a.output:
            raise ValueError(f'Token count mismatch: {row}')
        return start, row

    with ThreadPoolExecutor(a.concurrency) as pool:
        results = list(pool.map(request, range(a.concurrency)))
    window = max(s + r['elapsed_s'] for s, r in results) - min(s for s, _ in results)
    print(json.dumps(dict(iteration=iteration, seed=a.seed, concurrency=a.concurrency,
                          end_to_end_tps=sum(r['output'] for _, r in results) / window,
                          users=[r for _, r in results])), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url', default='http://127.0.0.1:9527')
    p.add_argument('--concurrency', type=int, choices=range(1, 17), default=1)
    p.add_argument('--input', type=int, default=4096)
    p.add_argument('--output', type=int, default=128)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--repeat', type=int, default=2)
    p.add_argument('--timeout', type=int, default=7200)
    args = p.parse_args()
    if min(args.input, args.output, args.repeat) < 1 or args.input + args.output > 1_000_000:
        p.error('Check context length and repeat count')
    for idx in range(args.repeat):
        batch(args, idx)

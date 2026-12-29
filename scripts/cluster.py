#!/usr/bin/env python3
"""Head-node controller for an eight-rank, single-copy deployment."""
import argparse
import concurrent.futures as cf
import fcntl
import ipaddress
import json
from pathlib import Path
import queue
import re
import secrets
import shlex
import signal
import socket
import subprocess as sp
import sys
import threading
import time
from urllib.request import urlopen

from verify_image import IMAGE, verify
from worker import GIB, command, require

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / '.local'
ACTIVE = STATE / 'run.json'
RANKS = range(8)
SSH = ['ssh', '-T', '-oBatchMode=yes', '-oStrictHostKeyChecking=yes',
       '-oUpdateHostKeys=no', '-oConnectTimeout=7', '-oServerAliveInterval=5', '-oServerAliveCountMax=2']
WEIGHTS = json.loads((ROOT / 'config/weights.lock.json').read_text())


def fabric(defaults, override):
    keys = {'netdevs', 'hcas', 'gid_index'}
    for item in (defaults, override):
        require(isinstance(item, dict) and item.keys() <= keys, 'unexpected fabric fields')
    result = {**defaults, **override}
    require(result.keys() == keys, 'fabric requires netdevs, hcas and gid_index')
    for key, limit in [('netdevs', 15), ('hcas', 63)]:
        pair = result[key]
        require(isinstance(pair, list) and len(pair) == 2 and pair[0] != pair[1],
                f'expected two distinct {key}')
        for name in pair:
            require(isinstance(name, str) and len(name) <= limit and
                    re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', name), f'invalid {key} name')
    gid = result['gid_index']
    require(type(gid) is int and 0 <= gid <= 255, 'gid_index must be an integer from 0 to 255')
    return result


def configuration(path):
    cfg = json.loads(path.read_text())
    nodes = cfg['nodes']
    require(len(nodes) == 8 and type(cfg['storage_rank']) is int and cfg['storage_rank'] in RANKS,
            'expected eight ranks and storage_rank between 0 and 7')
    for key in ('ip', 'host'):
        require(len(set(n[key] for n in nodes)) == 8, 'duplicate ' + key)
    # Inventories from the initial package use the original example fabric.
    defaults = cfg.get('fabric', json.loads(
        (ROOT / 'config/cluster.example.json').read_text())['fabric'])
    fabric(defaults, {})
    for n in nodes:
        n['fabric'] = fabric(defaults, n.get('fabric', {}))
        addr = ipaddress.IPv4Address(n['ip'])
        require(not (addr.is_loopback or addr.is_multicast or addr.is_unspecified), 'invalid IP')
        require(re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9-]{0,62}', n['host']), 'invalid short hostname')
    ports = (cfg['master_port'], cfg['api_port'])
    require(ports[0] != ports[1] and all(type(v) is int and 1024 <= v <= 65535 for v in ports),
            'expected distinct unprivileged ports')
    require(cfg['bind_address'] in ('127.0.0.1', '0.0.0.0', nodes[0]['ip']), 'invalid API bind')
    require(re.fullmatch(r'/(?:srv|opt|mnt|data)/[a-zA-Z0-9_-]+(?:/[a-zA-Z0-9_-]+)*',
                         cfg['data_dir']), 'use a dedicated absolute data_dir')
    cfg['engine'] = json.loads((ROOT / 'config/engine.json').read_text())
    cfg['network'] = dict(line.split('=', 1) for line in
                          (ROOT / 'config/network.env').read_text().splitlines() if line)
    cfg['revision'] = WEIGHTS['revision']
    return cfg


def parallel(function, ranks=RANKS, workers=8):
    with cf.ThreadPoolExecutor(workers) as pool:
        return list(pool.map(function, ranks))


def script(action, cfg, rank, tag):
    body = (ROOT / 'scripts/worker.py').read_text()
    if action == 'doctor':
        body += '\n' + (ROOT / 'scripts/doctor.py').read_text()
        body += '\nLOCK = ' + repr(WEIGHTS)
    if action == 'weights':
        body += '\n' + (ROOT / 'scripts/weights.py').read_text()
        body += '\nLOCK = ' + repr(WEIGHTS)
    return body + '\nrun(' + ','.join(map(repr, (action, cfg, rank, tag))) + ')\n'


def remote(cfg, i):
    return SSH + [cfg['nodes'][i]['host']] if i else []


def invoke(cfg, i, action, tag='', timeout=120):
    cmd = remote(cfg, i) + ['python3', '-I', '-']
    p = sp.run(cmd, input=script(action, cfg, i, tag),
               stderr=sp.PIPE if action == 'doctor' else None,
               stdout=None if action == 'weights' else sp.PIPE,
               text=True, timeout=timeout)
    require(p.returncode == 0, f'{action} failed on rank {i}')
    return (p.stdout or '').strip()


def distribute(cfg):
    # Stream once per worker. Never export the weight volume or local caches.
    archive = STATE / 'image.tar.zst'
    with archive.open('wb') as dest:
        with sp.Popen(['docker', 'save', IMAGE], stdout=sp.PIPE) as save:
            sp.run(['zstd', '-T2', '-1', '-q'], stdin=save.stdout, stdout=dest, check=True)
            require(save.wait() == 0, 'docker save failed')

    def transfer(i):
        cmd = remote(cfg, i) + ["bash -o pipefail -c 'zstd -dc | docker load'"]
        with archive.open('rb') as src:
            sp.run(cmd, stdin=src, timeout=3600, check=True)
        print('Verified rank', i, invoke(cfg, i, 'image'), flush=True)
    parallel(transfer, range(1, 8), 2)
    archive.unlink()


def unsafe(before, sample, streak):
    free = sample['available'] / GIB
    swapped = sample['swap_bytes'] - before['swap_bytes']
    low = free < 7 or (free < 10 and swapped > 48 * 2**20)
    count = streak + 1 if low else 0
    return count, free < 5 or count >= 2 or sample['oom'] > before['oom']


def monitor(cfg, tag):
    events = queue.Queue()
    procs = []
    stop = threading.Event()

    def read(i, proc):
        try:
            for line in proc.stdout:
                events.put((i, json.loads(line)))
        finally:
            events.put((i, None))

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    previous, seen, streak = {}, [time.monotonic()] * 8, [0] * 8
    try:
        for i in RANKS:
            proc = sp.Popen(remote(cfg, i) + ['python3', '-I', '-u', '-'],
                            stdin=sp.PIPE, stdout=sp.PIPE, text=True)
            procs.append(proc)
            proc.stdin.write(script('monitor', cfg, i, tag))
            proc.stdin.close()
            threading.Thread(target=read, args=(i, proc), daemon=True).start()
        while not stop.is_set() and not (STATE / (tag + '.stop')).exists():
            require(time.monotonic() - min(seen) <= 21, 'missing rank telemetry')
            try:
                i, row = events.get(timeout=1)
            except queue.Empty:
                continue
            require(row is not None, f'monitor exited on rank {i}')
            streak[i], trip = unsafe(previous.get(i, row), row, streak[i])
            require(not trip, f'rank {i} under memory pressure: {row}')
            previous[i], seen[i] = row, time.monotonic()
            if len(previous) == 8:
                tmp = STATE / (tag + '.tmp')
                tmp.write_text(json.dumps(previous))
                tmp.replace(STATE / (tag + '.health'))
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()
        for proc in procs:
            try:
                proc.wait(timeout=3)
            except sp.TimeoutExpired:
                proc.kill()
                proc.wait()


def shutdown(cfg, tag):
    parallel(lambda i: invoke(cfg, i, 'stop', tag))
    ACTIVE.unlink(missing_ok=True)


def supervise(cfg, tag, run_lock):
    try:
        parallel(lambda i: invoke(cfg, i, 'launch', tag))
        print('All ranks launched. Waiting for API readiness.', flush=True)
        monitor(cfg, tag)
    finally:
        print('Stopping ranks owned by', tag, flush=True)
        shutdown(cfg, tag)
        run_lock.close()


def api(cfg):
    host = cfg['bind_address']
    if host == '0.0.0.0':
        host = '127.0.0.1'
    address = f"http://{host}:{cfg['api_port']}"
    with urlopen(address + '/health', timeout=4) as response:
        require(response.status == 200, 'API unhealthy')
    with urlopen(address + '/v1/models', timeout=4) as response:
        models = json.load(response)['data']
    require(any(m['id'] == 'glm-5.4' for m in models), 'model missing')
    print('Ready:', address + '/v1')


def wait_ready(cfg, tag):
    end = time.monotonic() + 7200
    while time.monotonic() < end:
        require(ACTIVE.exists(), 'launch aborted, inspect .local/watch.log')
        if (STATE / (tag + '.health')).exists():
            try:
                api(cfg)
                return
            except (OSError, RuntimeError):
                pass
        time.sleep(5)
    (STATE / (tag + '.stop')).touch()
    raise TimeoutError('API readiness timed out, shutdown requested')


def stopped():
    handle = (STATE / 'supervisor.lock').open('a')
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return handle
    except BlockingIOError:
        handle.close()
        return None


def stop():
    if not ACTIVE.exists():
        print('No managed run.')
        return
    record = json.loads(ACTIVE.read_text())
    tag = record['tag']
    (STATE / (tag + '.stop')).touch()
    for _ in range(180):
        lock = stopped()
        if lock:
            if ACTIVE.exists():
                shutdown(record['cfg'], tag)
            lock.close()
            return
        time.sleep(1)
    raise TimeoutError('Supervisor still active. Inspect .local/watch.log')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'doctor', 'init', 'weights', 'mount', 'distribute',
                                          'check', 'start', 'stop', 'status', 'health', 'restart'])
    parser.add_argument('--inventory', type=Path, help='alternate inventory for doctor or plan')
    parser.add_argument('--json', action='store_true', help='machine-readable doctor output')
    args = parser.parse_args()
    action = args.action
    if args.inventory and action not in ('doctor', 'plan'):
        parser.error('--inventory is only available for doctor and plan')
    if args.json and action != 'doctor':
        parser.error('--json requires doctor')
    path = args.inventory or ROOT / 'config/cluster.json'
    try:
        cfg = configuration(path)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        parser.error(f'inventory: {exc}. See config/cluster.example.json')
    if action == 'doctor':
        from doctor import report
        def probe(i):
            try:
                return json.loads(invoke(cfg, i, 'doctor', timeout=65))
            except (OSError, ValueError, RuntimeError, sp.SubprocessError) as exc:
                return dict(rank=i, errors=[f'probe failed ({type(exc).__name__}), check SSH and Python'],
                            warnings=[], metrics={})
        raise SystemExit(report(parallel(probe), args.json))
    if action == 'plan':
        for i in RANKS:
            print(shlex.join(command(cfg, i, IMAGE, 'preview')))
        return
    require(socket.gethostname().split('.')[0] == cfg['nodes'][0]['host'], 'run on rank 0')
    STATE.mkdir(mode=0o700, exist_ok=True)
    if action in ('status', 'health'):
        record = json.loads(ACTIVE.read_text()) if ACTIVE.exists() else None
        rows = parallel(lambda i: json.loads(invoke(cfg, i, 'status')))
        for row in rows:
            info = row['container'] or {}
            print(f"rank {row['rank']}  {info.get('state', 'absent'):9} "
                  f"{row['available']/GIB:.2f} GiB available")
        if action == 'health':
            require(record and all(r['container'] and r['container']['tag'] == record['tag']
                                   and r['container']['state'] == 'running' for r in rows), 'rank mismatch')
            health = STATE / (record['tag'] + '.health')
            require(health.exists() and time.time() - health.stat().st_mtime < 21, 'stale watchdog')
            api(cfg)
        return
    with (STATE / 'control.lock').open('a') as control:
        fcntl.flock(control, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if action in ('stop', 'restart'):
            stop()
            if action == 'stop':
                return
        require(not ACTIVE.exists(), 'stop the managed run first')
        storage = cfg['storage_rank']
        if action == 'weights':
            invoke(cfg, storage, action, timeout=None)
            return
        if action == 'mount':
            invoke(cfg, storage, action)
            parallel(lambda i: invoke(cfg, i, action), [i for i in RANKS if i != storage])
            return
        if action == 'init':
            parallel(lambda i: invoke(cfg, i, 'init'))
            return
        cfg['layers'] = verify()
        if action == 'distribute':
            parallel(lambda i: invoke(cfg, i, 'init'))
            distribute(cfg)
            return
        parallel(lambda i: invoke(cfg, i, 'check'))
        print('Preflight passed on eight ranks.', flush=True)
        if action == 'check':
            return
        run_lock = stopped()
        require(run_lock is not None, 'supervisor already running')
        tag = secrets.token_hex(12)
        ACTIVE.write_text(json.dumps({'cfg': cfg, 'tag': tag}))
        try:
            with (STATE / 'watch.log').open('a') as log:
                sp.Popen([sys.executable, '-B', str(Path(__file__).resolve()), '_watch', tag,
                          str(run_lock.fileno())], stdin=sp.DEVNULL, stdout=log, stderr=log,
                         start_new_session=True, pass_fds=(run_lock.fileno(),))
        finally:
            run_lock.close()
    wait_ready(cfg, tag)


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == '_watch':
        record = json.loads(ACTIVE.read_text())
        require(record['tag'] == sys.argv[2], 'wrong deployment')
        supervise(record['cfg'], record['tag'], open(int(sys.argv[3]), 'a'))
    else:
        main()

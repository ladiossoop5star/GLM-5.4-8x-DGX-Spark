"""Per-rank operations. The head streams this program over SSH."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess as sp
import time

GIB = 1 << 30
LABEL = 'org.glm54eight.run'
IMAGE = 'glm54-eight:fp8'


def require(value, message):
    if not value:
        raise RuntimeError(message)


def output(*cmd):
    return sp.check_output(cmd, text=True, timeout=30).strip()


def identity():
    require(socket.gethostname().split('.')[0] == NODE['host'], 'wrong host')
    ips = json.loads(output('ip', '-j', '-4', 'addr', 'show', 'dev', 'enp1s0f0np0'))
    require(NODE['ip'] in [a['local'] for nic in ips for a in nic['addr_info']], 'wrong fabric IP')
    require(DIR.resolve() == DIR and DIR.is_dir() and DIR.owner() == output('id', '-un'),
            'data_dir must be a dedicated directory owned by the deployment account')


def sample():
    def fields(path):
        return {line.split()[0].rstrip(':'): int(line.split()[1])
                for line in Path(path).read_text().splitlines()
                if len(line.split()) > 1 and line.split()[1].isdigit()}
    m, v = fields('/proc/meminfo'), fields('/proc/vmstat')
    return {'available': m['MemAvailable'] * 1024, 'oom': v.get('oom_kill', 0),
            'swap_bytes': (v['pswpin'] + v['pswpout']) * os.sysconf('SC_PAGE_SIZE')}


def image():
    record = json.loads(output('docker', 'image', 'inspect', IMAGE))[0]
    layers = hashlib.sha256(json.dumps(record['RootFS']['Layers']).encode()).hexdigest()
    require(record['Architecture'] == 'arm64' and layers == CFG['layers'], 'image differs from head')
    return record['Id']


def current():
    names = output('docker', 'ps', '-a', '--format', '{{.Names}}').splitlines()
    if NAME not in names:
        return None
    info = json.loads(output('docker', 'inspect', NAME))[0]
    tag = info['Config']['Labels'].get(LABEL)
    return {'tag': tag, 'state': info['State']['Status'], 'id': info['Id']}


def storage_ready():
    if I == STORAGE:
        require(not WEIGHTS.is_mount(), 'storage rank must use local weights')
        require((DIR / 'verified').read_text().strip() == CFG['revision'], 'verify weights first')
    else:
        line = output('findmnt', '-rn', '-o', 'SOURCE,FSTYPE,OPTIONS', '-M', str(WEIGHTS)).split()
        require(line[0] == SOURCE and line[1] in ('nfs4', 'nfs') and 'ro' in line[2].split(','),
                'wrong NFS source or read/write mount')
    require(len(list(WEIGHTS.glob('*.safetensors'))) == 282, 'expected 282 weight files')
    require((WEIGHTS / 'config.json').is_file(), 'missing model config')


def init():
    for path in (WEIGHTS, DIR / 'cache', DIR / 'nvme-fp8-d8-v1'):
        require(not path.is_symlink(), f'symlink: {path}')
        if path == WEIGHTS and I != STORAGE and path.is_mount():
            storage_ready()
            continue
        path.mkdir(mode=0o700, exist_ok=True)
        if path == WEIGHTS:
            if I == STORAGE:
                require(not path.is_mount(), 'expected local weight directory')
                path.chmod(0o755)
        else:
            require(path.stat().st_mode & 0o077 == 0, f'expected private directory: {path}')


def mount():
    if I == STORAGE:
        storage_ready()
        for j, peer in enumerate(CFG['nodes']):
            if j != I:
                sp.run(['sudo', '-n', 'exportfs', '-i', '-o',
                        'ro,sync,root_squash,all_squash,no_subtree_check,secure',
                        peer['ip'] + ':' + str(WEIGHTS)], check=True)
    elif not WEIGHTS.is_mount():
        require(not any(WEIGHTS.iterdir()), 'refuse to cover local data')
        sp.run(['sudo', '-n', 'mount', '-t', 'nfs4', '-o',
                'ro,nosuid,nodev,noexec,vers=4.2,proto=tcp,nconnect=8,rsize=1048576,hard,timeo=100,retrans=3',
                SOURCE, str(WEIGHTS)], check=True)
    storage_ready()


def preflight():
    require(current() is None, 'container name already in use')
    storage_ready()
    require(sample()['available'] >= 100 * GIB, 'need 100 GiB MemAvailable before startup')
    require(not output('nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'),
            'GPU already in use')
    for port in (CFG['api_port'], CFG['master_port']):
        require(not output('ss', '-Hln', 'sport = :' + str(port)), f'port {port} in use')
    for dev in ('rocep1s0f0', 'roceP2p1s0f0'):
        port = Path('/sys/class/infiniband') / dev / 'ports/1'
        require('ACTIVE' in (port / 'state').read_text(), f'{dev} inactive')
        require('RoCE v2' in (port / 'gid_attrs/types/3').read_text(), 'expected RoCE v2 GID 3')
    for path in (DIR / 'cache', DIR / 'nvme-fp8-d8-v1'):
        require(path.resolve() == path and path.is_dir() and path.stat().st_mode & 0o077 == 0,
                f'unsafe cache path: {path}')
        require(shutil.disk_usage(path).free > 64 * GIB, 'less than 64 GiB disk headroom')
        require(output('findmnt', '-rn', '-o', 'SOURCE', '-T', str(path)).startswith('/dev/nvme'),
                'cache requires local NVMe')
    return image()


def command(cfg, rank, iid, tag):
    root = Path(cfg['data_dir'])
    engine = cfg['engine']
    env = dict(engine['environment'], **cfg['network'], VLLM_HOST_IP=cfg['nodes'][rank]['ip'])
    cmd = ['docker', 'run', '--pull=never', '-d', '--name', f'glm54-eight-r{rank}',
           '--label', LABEL + '=' + tag, '--restart=no', '--stop-timeout=60',
           '--network=host', '--ipc=host', '--gpus=all', '--device=/dev/infiniband:/dev/infiniband',
           '--cap-add=IPC_LOCK', '--ulimit=memlock=-1:-1', '--ulimit=nofile=1048576:1048576']
    for src, dst, mode in [('weights', '/models/glm-5.4', 'ro'), ('cache', '/compile-cache', 'rw'),
                           ('nvme-fp8-d8-v1', '/conversations', 'rw')]:
        cmd.extend(['-v', f'{root / src}:{dst}:{mode}'])
    for k, v in env.items():
        cmd.extend(['-e', f'{k}={v}'])
    cmd.extend(['--entrypoint', 'vllm', iid, 'serve', '/models/glm-5.4',
                '--host', cfg['bind_address'], '--port', str(cfg['api_port']),
                '--node-rank', str(rank), '--master-addr', cfg['nodes'][0]['ip'],
                '--master-port', str(cfg['master_port'])])
    for k, v in engine['options'].items():
        cmd.append(k)
        if v is not None:
            cmd.append(v)
    for k, v in engine['structured'].items():
        cmd.extend([k, json.dumps(v, separators=(',', ':'))])
    if rank:
        cmd.append('--headless')
    return cmd


def run(action, cfg, rank, tag):
    global CFG, I, NODE, DIR, STORAGE, WEIGHTS, SOURCE, NAME
    CFG, I, NODE = cfg, rank, cfg['nodes'][rank]
    DIR, STORAGE = Path(cfg['data_dir']), cfg['storage_rank']
    WEIGHTS = DIR / 'weights'
    SOURCE = cfg['nodes'][STORAGE]['ip'] + ':' + str(WEIGHTS)
    NAME = f'glm54-eight-r{rank}'
    identity()
    if action == 'init':
        init()
    elif action == 'weights':
        require(I == STORAGE and not WEIGHTS.is_mount() and not WEIGHTS.is_symlink(), 'storage only')
        download()
    elif action == 'mount':
        require(WEIGHTS.resolve() == WEIGHTS, 'unsafe NFS path')
        mount()
    elif action == 'image':
        print(image())
    elif action == 'check':
        print(preflight())
    elif action == 'launch':
        iid = preflight()
        print(output(*command(cfg, I, iid, tag)))
    elif action == 'status':
        print(json.dumps({'rank': I, 'container': current(), **sample()}))
    elif action == 'stop':
        item = current()
        if item:
            require(tag and item['tag'] == tag, 'refusing to stop a different deployment')
            sp.run(['docker', 'stop', '-t', '60', item['id']], check=True)
            sp.run(['docker', 'rm', item['id']], check=True)
    elif action == 'monitor':
        while True:
            item = current()
            require(item and item['tag'] == tag and item['state'] == 'running', 'rank unavailable')
            print(json.dumps(sample()), flush=True)
            time.sleep(3)
    else:
        raise ValueError(action)

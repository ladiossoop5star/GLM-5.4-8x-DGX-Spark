"""Read-only checks. The head appends this module to worker.py for each probe."""
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess as sp
import sys

if __name__ != '__main__':
    from worker import GIB, check_address, check_rail, output, require, sample


def diagnose(cfg, rank):
    node = cfg['nodes'][rank]
    storage = rank == cfg['storage_rank']
    base = Path(cfg['data_dir'])
    metrics, errors, warnings = {}, [], []
    result = dict(rank=rank, errors=errors, warnings=warnings, metrics=metrics)
    if socket.gethostname().split('.')[0] != node['host']:
        errors.append('wrong hostname, check the inventory and SSH target')
        return result

    def check(label, probe):
        try:
            return probe()
        except (OSError, ValueError, RuntimeError, sp.SubprocessError, KeyError, IndexError) as exc:
            detail = str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__
            errors.append(f'{label}: {detail}')
            return None

    if sys.version_info < (3, 10):
        errors.append('Python 3.10 or newer required')
    if platform.machine() != 'aarch64':
        errors.append('ARM64 host required')
    tools = ['ip', 'ss', 'docker', 'nvidia-smi', 'findmnt', 'zstd', 'sudo', 'id']
    tools += ['exportfs'] if storage else ['mount', 'mount.nfs4']
    if rank == 0:
        tools += ['git', 'patch', 'flock', 'ssh', 'bash']
    missing = [name for name in tools if not shutil.which(name)]
    if missing:
        errors.append('missing tools: ' + ', '.join(missing))
    if storage:
        if importlib.util.find_spec('requests') is None:
            errors.append('install requests for isolated system Python on storage rank')
        if not Path('/proc/fs/nfsd/threads').exists():
            warnings.append('check NFS server status before export')
    check('primary address', lambda: check_address(node))
    for i in range(2):
        value = check(f'rail {i}', lambda: check_rail(node['fabric'], i))
        metrics[f'mtu{i}'] = value

    def gpu():
        name = output('nvidia-smi', '--query-gpu=name', '--format=csv,noheader')
        require(len(name.splitlines()) == 1 and 'GB10' in name, 'expected one NVIDIA GB10')
        if output('nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'):
            warnings.append('GPU in use')

    def docker():
        runtimes = json.loads(output('docker', 'info', '--format', '{{json .Runtimes}}'))
        if 'nvidia' not in runtimes and not shutil.which('nvidia-container-runtime-hook'):
            warnings.append('check NVIDIA container runtime or CDI configuration')
        if rank == 0:
            output('docker', 'buildx', 'version')

    def resources():
        available = sample()['available'] / GIB
        metrics['ram_gib'] = round(available, 1)
        if available < 100:
            warnings.append('under 100 GiB MemAvailable for a fresh start')
        for port in (cfg['api_port'], cfg['master_port']):
            if output('ss', '-Hln', 'sport = :' + str(port)):
                warnings.append(f'port {port} in use')

    def storage_check():
        require(base.resolve() == base, 'data_dir must not traverse symlinks')
        existing = base
        while not existing.exists():
            existing = existing.parent
        if existing != base:
            warnings.append('create the data directory before init, disk estimate uses parent')
        else:
            require(base.is_dir() and base.stat().st_uid == os.geteuid(), 'check owner of data_dir')
            require(os.access(base, os.W_OK | os.X_OK), 'data_dir is not writable')
        dev = output('findmnt', '-rn', '-o', 'SOURCE', '-T', str(existing))
        require(dev.startswith('/dev/nvme'), 'local NVMe data directory required')
        free = shutil.disk_usage(existing).free / GIB
        metrics['free_gib'] = round(free, 1)
        pending = 0
        if storage:
            folder = base / 'weights'
            require(not folder.is_mount() and not folder.is_symlink(), 'nonlocal weight directory')
            for name, (size, _) in LOCK['files'].items():
                path = folder / name
                require(not path.is_symlink(), 'unexpected weight symlink')
                if not path.exists():
                    pending += size
                else:
                    require(path.stat().st_size == size, f'wrong size for {name}')
        metrics['download_gib'] = round(pending / GIB, 1)
        if free <= 64 or (pending and free < pending / GIB + 100):
            errors.append('insufficient NVMe space for remaining weights and free-space reserve')
        elif free - pending / GIB < 164:
            warnings.append('less than 100 GiB left for disk KV after the 64 GiB reserve')

    check('GPU', gpu)
    check('Docker', docker)
    check('resources', resources)
    check('storage', storage_check)
    return result


def report(rows, as_json=False):
    """Warnings describe a live or unprepared host. Only errors block the probe."""
    for i in (0, 1):
        values = {r['metrics'].get(f'mtu{i}') for r in rows} - {None}
        if len(values) > 1:
            for row in rows:
                row['warnings'].append(f'MTU mismatch across ranks on rail {i}')
    failed = sum(bool(r['errors']) for r in rows)
    if as_json:
        print(json.dumps({'failed_ranks': failed, 'ranks': rows}))
    else:
        for r in rows:
            m = r['metrics']
            state = 'FAIL' if r['errors'] else ('WARN' if r['warnings'] else 'OK')
            print(f"rank {r['rank']} {state:4}  available {m.get('ram_gib', '-')} GiB"
                  f"  disk free {m.get('free_gib', '-')} GiB"
                  f"  pending {m.get('download_gib', '-')} GiB"
                  f"  MTU {m.get('mtu0')}/{m.get('mtu1')}")
            for level, key in [('error', 'errors'), ('warning', 'warnings')]:
                for text in r[key]:
                    print(f'  {level}: {text}')
        print(f'{len(rows) - failed}/{len(rows)} ranks without blocking errors')
    return int(bool(failed))

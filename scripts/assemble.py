#!/usr/bin/env python3
"""Rebuild only the inference files used by the eight-rank profile."""
import argparse
import ast
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT / 'config/sources.lock.json').read_bytes())
BUILD = ROOT / '.build'
SITE = '/usr/local/lib/python3.14/dist-packages'


def verify(path, digest):
    if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Integrity check failed: {path}')
    return path


def fetch(job):
    url, dest, digest = job
    if dest.exists():
        return verify(dest, digest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            with urlopen(url, timeout=45) as response:
                data = response.read()
            break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'Unexpected upstream content for {dest.name}')
    dest.write_bytes(data)
    return dest


def upstream():
    t, w = LOCK['tonyd'], LOCK['willy']
    src = BUILD / 'sources'
    jobs = [(f"https://raw.githubusercontent.com/{t['repo']}/{t['commit']}/{name}",
             src / name, digest) for name, digest in t['files'].items()]
    jobs += [(f"https://huggingface.co/{w['repo']}/raw/{w['revision']}/serve/patches/{name}",
              src / name, digest) for name, digest in w['patches'].items()]
    m = LOCK['marlin']
    jobs += [(f"https://raw.githubusercontent.com/{m['repo']}/{m['commit']}/{name}",
              src / name, digest) for name, digest in m['files'].items()]
    with cf.ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, jobs))
    return src


def day0():
    """Read the 23 stock inputs without starting vLLM or mounting a GPU."""
    base = LOCK['image']
    src = BUILD / 'day0'
    if not all((src / n).is_file() for n in LOCK['day0']):
        if subprocess.run(['docker', 'image', 'inspect', base],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
            subprocess.run(['docker', 'pull', '--platform=linux/arm64', base], check=True)
        cid = subprocess.check_output(['docker', 'create', '--network=none',
                                       '--entrypoint=/bin/true', base], text=True).strip()
        try:
            for name in LOCK['day0']:
                dest = src / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(['docker', 'cp', f'{cid}:{SITE}/{name}', str(dest)], check=True)
        finally:
            subprocess.run(['docker', 'rm', '-v', cid], check=True)
    return src


def adapt(text, number):
    # Day-0 lacks the tiered expert offloader and DFlash pipeline hooks.
    if number == 29:
        text = text.replace(' from vllm import tiers\n', '+import os\n')
        text = text.replace('+    tiers.set_slot(layer.layer_idx)\n', '')
        text = text.replace('     spec_decode_needs_target_embed,\n', '')
        text = text.replace('     def _cache_aux_pp_layout(self) -> None:',
                            '     def _bind_next_norms(self) -> None:')
        text = re.sub(r" +...a stage takes the taps.*\n +class gives a tap.*\n", "", text)
    if number == 33:
        text = text.replace('self.update_pp_decode_requests(self.replays_decode_graph(scheduler_output))',
                            'self.update_pp_decode_requests()')
    return text


def apply_willy(out, patch):
    for group in adapt(patch.read_text(), int(patch.name[:4])).split('diff --git ')[1:]:
        name = group.split(' b/')[1].splitlines()[0]
        if name not in LOCK['outputs'] or not re.fullmatch(r'vllm/[\w/]+\.py', name):
            raise ValueError(name)
        dest = out / name
        text = dest.read_text() if dest.is_file() else ''
        for block in re.split('^@@ ', group, flags=re.M)[1:]:
            lines = block.splitlines(keepends=True)[1:]
            old = ''.join(line[1:] for line in lines if line[0] in ' -')
            new = ''.join(line[1:] for line in lines if line[0] in ' +')
            if not old and not text:
                text = new
                continue
            if not old or old not in text:
                raise ValueError(f'{patch.name}: missing context in {name}')
            pos = text.index(old)
            if text.count(old) > 1:
                offset = int(block.split(',')[0][1:]) - 1
                pos = len(''.join(text.splitlines(True)[:offset]))
                if not text.startswith(old, pos):
                    raise ValueError(f'Ambiguous hunk in {name}')
            text = text[:pos] + new + text[pos + len(old):]
        ast.parse(text)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text)


def assemble(stock, src, out):
    for name, digest in LOCK['day0'].items():
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(verify(stock / name, digest), out / name)
    for name, digest in LOCK['tonyd']['files'].items():
        dest = out / name.removeprefix('engine/').removeprefix('overlays/')
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(verify(src / name, digest), dest)
    # Only the compiler stage uses these six pinned vLLM files.
    marlin = LOCK['marlin']
    for name, digest in marlin['files'].items():
        dest = out / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(verify(src / name, digest), dest)
    unit = out / marlin['unit']
    shutil.copyfile(unit.with_name('marlin_template.h'), unit)
    for patch in sorted((ROOT / 'patches').glob('*.patch')):
        subprocess.run(['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i', str(patch)],
                       cwd=out, check=True)
    for name in ('gather54.py', 'select54.py', 'hfx_index.py', 'long8.py', 'stripe54.py'):
        shutil.copyfile(ROOT / 'patches' / name, out / 'vllm' / name)
    for name, digest in sorted(LOCK['willy']['patches'].items()):
        apply_willy(out, verify(src / name, digest))
    verify(unit, marlin['unit_sha256'])
    for name, digest in marlin['files'].items():
        verify(out / name, digest)
    expected = set(LOCK['outputs']) | set(marlin['files']) | {marlin['unit']}
    if {str(p.relative_to(out)) for p in out.rglob('*') if p.is_file()} != expected:
        raise ValueError('Unexpected files in overlay')
    for name, digest in LOCK['outputs'].items():
        verify(out / name, digest)
    (out / 'scheduler').mkdir()
    for name, digest in LOCK['scheduler'].items():
        shutil.copyfile(verify(ROOT / 'scheduler' / name, digest), out / 'scheduler' / name)
    for path in out.rglob('*'):
        path.chmod(0o755 if path.is_dir() else 0o644)
    for name in ('Dockerfile', 'NOTICE', 'LICENSE'):
        shutil.copyfile(ROOT / name, out / name)
    shutil.copytree(ROOT / 'licenses', out / 'licenses')
    print('Verified 41 vLLM Python files, Marlin CUDA inputs, verbs C++ and 3 scheduler files.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--day0', type=Path, help='local stock site-packages containing vllm/')
    args = parser.parse_args()
    sources = upstream()
    stock = args.day0 or day0()
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        tmp = Path(tmp)
        assemble(stock, sources, tmp)
        dst = BUILD / 'context'
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(tmp, dst)

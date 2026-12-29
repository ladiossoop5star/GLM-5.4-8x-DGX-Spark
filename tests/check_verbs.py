"""Compile the pinned verbs source on CPU. No model, Docker or RDMA device required."""
import ctypes
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from assemble import LOCK, fetch, verify


def main():
    src = 'roce_1shot/roce_1shot_verbs.cpp'
    t = LOCK['tonyd']
    url = f"https://raw.githubusercontent.com/{t['repo']}/{t['commit']}/engine/{src}"
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / src
        fetch((url, path, t['files']['engine/' + src]))
        for diff in sorted((ROOT / 'patches').glob('*.patch')):
            for part in re.split('(?m)(?=^--- a/)', diff.read_text()):
                if part.startswith('--- a/' + src + '\n'):
                    subprocess.run(['patch', '--batch', '--fuzz=0', '-p1'], cwd=folder,
                                   input=part, text=True, check=True)
        verify(path, LOCK['outputs'][src])
        so = Path(folder) / 'verbs.so'
        subprocess.run(['g++', '-std=c++17', '-O3', '-Wall', '-fPIC', '-shared', str(path),
                        '-o', str(so), '-libverbs', '-lpthread'], check=True)
        lib = ctypes.CDLL(str(so))
        if (lib.roce_ar_world(), lib.roce_ar_rails()) != (8, 2):
            raise RuntimeError('unexpected topology')
        create = lib.roce_dual_create
        create.restype = ctypes.c_void_p
        create.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        # These cases must return before any memory registration or device access.
        for a, b, gid in [(b'', b'b', 3), (b'a', b'a', 3), (b'a', b'b', -1), (b'a', b'b', 256)]:
            if create(0, a, b, gid):
                raise RuntimeError('invalid rail configuration accepted')
    print('Verified patched C++ hash, 8-rank dual-rail ABI and input guards.')


if __name__ == '__main__':
    main()

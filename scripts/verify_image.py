"""Verify the image in a short-lived container without networking or GPU access."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
IMAGE = 'glm54-eight:fp8'
SITE = '/usr/local/lib/python3.14/dist-packages/'
CHECK = """
import ast, ctypes, hashlib, json, pathlib, sys
stripe = ctypes.CDLL('/opt/libstripe54.so')
launch = stripe.run_stripe
launch.argtypes = [ctypes.c_int] * 2 + [ctypes.c_void_p] * 7
launch.restype = ctypes.c_int
for rank, rows in ((-1, 3), (8, 3), (0, 0), (0, 9)):
    if launch(rank, rows, *([None] * 7)) != -1:
        sys.exit('invalid Marlin dimensions accepted')
lib = ctypes.CDLL('/opt/flash-syslib/libroce_1shot_verbs.so')
if not hasattr(lib, "roce_dual_create") or (lib.roce_ar_world(), lib.roce_ar_rails()) != (8, 2):
    sys.exit("wrong ABI")
for name, digest in json.load(sys.stdin).items():
    data = pathlib.Path(name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        sys.exit('digest mismatch: '+name)
    if name.endswith('.py'):
        ast.parse(data, filename=name)
print("Verified deployed Python, policy, Marlin entry point and 8x2 verbs ABI", flush=True)
"""


def inspect(image=IMAGE):
    raw = subprocess.check_output(['docker', 'image', 'inspect', image])
    info = json.loads(raw)[0]
    if info['Architecture'] != 'arm64' or info['Os'] != 'linux':
        raise ValueError('Expected Linux ARM64')
    # Docker containerd and overlay2 expose different identifiers for the same image.
    layers = json.dumps(info['RootFS']['Layers']).encode()
    return info['Id'], hashlib.sha256(layers).hexdigest()


def verify(image=IMAGE):
    iid, layers = inspect(image)
    lock = json.loads((ROOT / 'config/sources.lock.json').read_bytes())
    expected = {SITE + f: h for f, h in lock['outputs'].items() if f.startswith('vllm/')}
    expected.update({'/opt/r3/' + f: h for f, h in lock['scheduler'].items()})
    subprocess.run(['docker', 'run', '--rm', '-i', '--network=none', '--read-only',
                    '--cap-drop=ALL', '--security-opt=no-new-privileges', '--memory=512m',
                    '--cpus=1', '--entrypoint=python3', iid, '-B', '-c', CHECK],
                   text=True, input=json.dumps(expected), check=True)
    return layers


if __name__ == '__main__':
    print(verify(sys.argv[1] if len(sys.argv) > 1 else IMAGE))

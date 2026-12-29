"""Run the real supervisor against eight simulated workers in a temporary directory."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
# No Docker, sudo, SSH, external requests or host modifications.
FAKE = """
def run(action, cfg, i, tag):
    import json, time
    from pathlib import Path
    rank = Path('.local') / ('sim-' + str(i))
    if action == 'launch':
        rank.write_text(tag)
    elif action == 'monitor':
        while True:
            print(json.dumps(dict(available=15*2**30, swap_bytes=0, oom=0)), flush=True)
            time.sleep(.15)
    elif action == 'stop':
        if rank.exists() and rank.read_text() != tag:
            raise RuntimeError('wrong tag')
        rank.unlink(missing_ok=True)
    elif action == 'status':
        print(json.dumps(dict(rank=i, available=15*2**30, container=dict(
            tag=rank.read_text(), state='running') if rank.exists() else None)))
    elif action != 'check':
        raise RuntimeError('unexpected command')
"""

class Supervisor(unittest.TestCase):
    def test_start_status_stop(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shutil.copytree(ROOT / 'config', root / 'config',
                            ignore=shutil.ignore_patterns('cluster.json'))
            shutil.copyfile(ROOT / 'config/cluster.example.json', root / 'config/cluster.json')
            folder = root / 'scripts'
            folder.mkdir()
            for name in ['verify_image.py', 'worker.py', 'cluster.py']:
                shutil.copyfile(ROOT / 'scripts' / name, folder / name)
            with (folder / 'worker.py').open('a') as f:
                f.write(FAKE)
            # The detached child executes cluster.py directly. Stub the four
            # external boundaries in that copy so both processes stay offline.
            path = folder / 'cluster.py'
            overrides = """
socket.gethostname = lambda: 'gb10-01'
remote = lambda *_: []
verify = lambda: 'test-only'
api = lambda _: None
"""
            text = path.read_text()
            marker = "if __name__ == '__main__':"
            self.assertIn(marker, text)
            path.write_text(text.replace(marker, overrides + '\n' + marker))

            def call(action):
                result = subprocess.run([sys.executable, '-B', str(path), action], cwd=root,
                                        timeout=30, text=True, capture_output=True)
                log = root / '.local/watch.log'
                self.assertEqual(result.returncode, 0, result.stderr + (log.read_text() if log.exists() else ''))
                return result.stdout
            try:
                call('start')
                self.assertEqual(call('health').count('running'), 8)
                self.assertEqual(len(json.loads((root / '.local/run.json').read_bytes())['cfg']['nodes']), 8)
            finally:
                call('stop')
            self.assertEqual(call('status').count('absent'), 8)
            self.assertFalse((root / '.local/run.json').exists())

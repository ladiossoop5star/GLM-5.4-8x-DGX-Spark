"""Offline tests. No model, network access or container runtime required."""
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ('scripts', 'scheduler', 'bench')]
import assemble
import cluster
from policy54 import Controller
import stream
import worker
import weights

EXAMPLE = ROOT / 'config/cluster.example.json'


class Release(unittest.TestCase):
    def setUp(self):
        self.cfg = cluster.configuration(EXAMPLE)

    def test_reject_bad_inventory(self):
        for bad in ('duplicate', 'alias', 'short', 'storage', 'path', 'port'):
            cfg = copy.deepcopy(self.cfg)
            if bad == 'duplicate':
                cfg['nodes'][1]['ip'] = cfg['nodes'][0]['ip']
            if bad == 'alias':
                cfg['nodes'][1]['host'] = '-oProxyCommand=invalid'
            if bad == 'short':
                cfg['nodes'].pop()
            if bad == 'storage':
                cfg['storage_rank'] = 8
            if bad == 'path':
                cfg['data_dir'] = '/srv/../var'
            if bad == 'port':
                cfg['api_port'] = cfg['master_port']
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as d:
                p = Path(d) / 'bad.json'
                p.write_text(json.dumps(cfg))
                with self.assertRaises(RuntimeError):
                    cluster.configuration(p)

    def test_eight_ranks(self):
        for i in range(8):
            args = worker.command(self.cfg, i, 'image', 'run-test')
            def value(flag):
                return args[args.index(flag) + 1]
            for k, v in {'--tensor-parallel-size': '8', '--decode-context-parallel-size': '8',
                         '--pipeline-parallel-size': '1', '--kv-cache-dtype': 'fp8_ds_mla',
                         '--nnodes': '8', '--node-rank': str(i), '--max-num-seqs': '16',
                         '--gpu-memory-utilization': '0.88', '--max-model-len': '1000000',
                         '--kv-cache-memory-bytes': '39000000000'}.items():
                self.assertEqual(value(k), v)
            self.assertEqual('--headless' in args, i > 0)
            self.assertEqual(json.loads(value('--speculative-config'))['num_speculative_tokens'], 2)
            disk = json.loads(value('--kv-transfer-config'))['kv_connector_extra_config']
            self.assertTrue(disk['offload_prompt_only'])
            self.assertIn('VLLM_GLM_LOOP_SPLIT_STREAM=256', args)
            self.assertIn('VLLM_ROCE_1SHOT_DCP=1', args)
            self.assertIn('--enable-prefix-caching', args)
            self.assertIn('VLLM_HOST_IP=' + self.cfg['nodes'][i]['ip'], args)
            self.assertEqual(sum(a.endswith(':/models/glm-5.4:ro') for a in args), 1)

    def test_remote_payloads_compile(self):
        for action in ['weights', 'mount', 'launch', 'monitor', 'stop']:
            compile(cluster.script(action, self.cfg, 0, 'owned'), action, 'exec')

    def test_stop_cannot_take_another_run(self):
        with patch.object(worker, 'identity'), patch.object(worker, 'current', return_value={
                'tag': 'foreign', 'id': 'other'}), patch.object(worker.sp, 'run') as op:
            with self.assertRaisesRegex(RuntimeError, 'different deployment'):
                worker.run('stop', self.cfg, 4, 'owned')
            op.assert_not_called()

    def test_owned_stop_uses_id(self):
        with patch.object(worker, 'identity'), patch.object(worker, 'current', return_value={
                'tag': 'owned', 'id': 'abc123'}), patch.object(worker.sp, 'run') as op:
            worker.run('stop', self.cfg, 7, 'owned')
            self.assertEqual([call.args[0][-1] for call in op.call_args_list], ['abc123'] * 2)

    def test_storage_outside_head(self):
        self.cfg['storage_rank'] = 6
        with patch.object(worker, 'identity'), patch.object(worker, 'mount'):
            worker.run('mount', self.cfg, 0, '')
            self.assertEqual(worker.SOURCE, self.cfg['nodes'][6]['ip'] + ':/srv/glm54-eight/weights')
            with self.assertRaises(RuntimeError):
                worker.run('weights', self.cfg, 0, '')

    def test_watchdog(self):
        def row(available, swap=0, oom=0):
            return dict(available=available * worker.GIB, swap_bytes=swap * 2**20, oom=oom)
        for free, swap, oom, streak, expected in [(13, 0, 0, 0, False), (6, 0, 0, 0, False),
                                                 (6, 0, 0, 1, True), (4, 0, 0, 0, True),
                                                 (9, 50, 0, 1, True), (13, 0, 1, 0, True)]:
            self.assertEqual(cluster.unsafe(row(12), row(free, swap, oom), streak)[1], expected)

    def test_adaptive_budget(self):
        ctl = Controller(json.loads((ROOT / 'scheduler/policy.json').read_bytes()))
        self.assertEqual(ctl.select(0, True), 1024)
        for i in range(4):
            ctl.observe(i + 1, 2.3)
        self.assertEqual(ctl.select(6, True), 768)
        self.assertEqual(ctl.select(7, False), 1024)

    def test_lock_files(self):
        fs = cluster.WEIGHTS['files']
        self.assertEqual(sum(n.endswith('.safetensors') for n in fs), 282)
        self.assertEqual(sum(e[0] for e in fs.values()), 406745033305)
        for n, (size, sig) in fs.items():
            self.assertEqual(Path(n).name, n)
            self.assertIn(len(sig), (40, 64))
            self.assertEqual(weights.digest(size, sig).digest_size * 2, len(sig))
        self.assertEqual(len(assemble.LOCK['outputs']), 42)
        for name, h in assemble.LOCK['scheduler'].items():
            assemble.verify(ROOT / 'scheduler' / name, h)
        for name in ['gather54.py', 'select54.py', 'hfx_index.py', 'long8.py', 'stripe54.py']:
            assemble.verify(ROOT / 'patches' / name, assemble.LOCK['outputs']['vllm/' + name])

    def test_integrity_failure(self):
        with self.assertRaises(ValueError):
            assemble.verify(EXAMPLE, hashlib.sha256(b'changed').hexdigest())

    def test_stream_events(self):
        data = b'data: {"choices":[{"text":"one"}]}\n\ndata: {"choices":[{"text":" two"}]}\n'
        data += b'data: {"choices":[],"usage":{"prompt_tokens":64,"completion_tokens":2}}\n'
        with patch.object(stream.time, 'monotonic', side_effect=[1., 1.25]):
            out = stream.read_events(io.BytesIO(data), 0)
        self.assertEqual(out['ttft_s'], 1)
        self.assertEqual(out['decode_tps'], 4)
        self.assertIsNone(out['cached'])

    def test_patch_refuses_wrong_context(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / '0030-test.patch'
            p.write_text('diff --git a/vllm/config/vllm.py b/vllm/config/vllm.py\n'
                         '@@ -1 +1 @@\n-wrong\n+edit\n')
            with self.assertRaisesRegex(ValueError, 'missing context'):
                assemble.apply_willy(Path(d), p)


if __name__ == '__main__':
    unittest.main()

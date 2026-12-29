"""Network inventory and read-only diagnostics without a GPU, SSH server or RDMA."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import cluster
import doctor
import worker

EXAMPLE = ROOT / 'config/cluster.example.json'


class Fabric(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(EXAMPLE.read_bytes())
        self.fabric = self.cfg['fabric']
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)

    def read_config(self):
        inventory = self.base / 'cluster.json'
        inventory.write_text(json.dumps(self.cfg))
        return cluster.configuration(inventory)

    def environment(self, rank):
        args = worker.command(self.read_config(), rank, 'image', 'test')
        return dict(args[i + 1].split('=', 1) for i, x in enumerate(args) if x == '-e')

    def test_original_inventory(self):
        reference = self.environment(0)
        del self.cfg['fabric']
        self.assertEqual(self.environment(0), reference)
        self.assertEqual(reference['VLLM_ROCE_1SHOT_DEV2'], self.fabric['hcas'][1])

    def test_node_override_and_pair_order(self):
        self.cfg['nodes'][1]['fabric'] = {
            'netdevs': ['eth8', 'eth9'], 'hcas': ['mlx5_2', 'mlx5_3'], 'gid_index': 5}
        env = self.environment(1)
        for key in ('MN_IF_NAME', 'GLOO_SOCKET_IFNAME', 'TP_SOCKET_IFNAME',
                    'OMPI_MCA_btl_tcp_if_include'):
            self.assertEqual(env[key], 'eth8')
        self.assertEqual(env['NCCL_SOCKET_IFNAME'], 'eth8,eth9')
        self.assertEqual(env['UCX_NET_DEVICES'], 'mlx5_2:1,mlx5_3:1')
        self.assertEqual(env['NCCL_IB_HCA'], 'mlx5_2,mlx5_3')
        self.assertEqual(env['VLLM_ROCE_1SHOT_DEV'], 'mlx5_2')
        self.assertEqual(env['VLLM_ROCE_1SHOT_DEV2'], 'mlx5_3')
        self.assertEqual(env['VLLM_ROCE_1SHOT_GID'], '5')
        self.assertEqual(env['NCCL_IB_GID_INDEX'], '5')
        self.assertEqual(self.environment(2)['VLLM_ROCE_1SHOT_GID'], '3')

    def test_invalid_values(self):
        for override in [{'hcas': ['x', 'x']}, {'netdevs': ['a', '../b']},
                         {'netdevs': ['a,b', 'b']}, {'hcas': ['only_one']},
                         {'netdevs': ['a', 'b' * 16]}, {'gid_index': True},
                         {'gid_index': -1}, {'gid_index': 256}, {'gid': 3}]:
            with self.subTest(override=override), self.assertRaises(RuntimeError):
                cluster.fabric(self.fabric, override)

    def test_rail_binding(self):
        fabric = {'hcas': ['ib0', 'ib1'], 'netdevs': ['p0', 'p1'], 'gid_index': 7}
        port = self.base / 'infiniband/ib1/ports/1'
        for name, val in [('state', '4: ACTIVE'), ('gid_attrs/types/7', 'RoCE v2'),
                          ('gid_attrs/ndevs/7', 'p1'), ('gids/7', '::ffff:c000:201')]:
            (port / name).parent.mkdir(exist_ok=True, parents=True)
            (port / name).write_text(val)
        net = self.base / 'net/p1'
        net.mkdir(parents=True)
        (net / 'mtu').write_text('1500')
        (net / 'operstate').write_text('up')
        self.assertEqual(worker.check_rail(fabric, 1, self.base), 1500)
        for path, bad in [(port / 'gid_attrs/ndevs/7', 'p0'), (port / 'gid_attrs/types/7', 'RoCE v1'),
                          (port / 'gids/7', '::'), (port / 'state', '1: DOWN'),
                          (net / 'operstate', 'down')]:
            orig = path.read_text()
            with self.subTest(path=path), self.assertRaises(RuntimeError):
                path.write_text(bad)
                worker.check_rail(fabric, 1, self.base)
            path.write_text(orig)

    def test_worker_read_only(self):
        cfg = self.read_config()
        # Execute the exact serialized SSH program with a deliberately wrong hostname.
        program = cluster.script('doctor', cfg, 0, '')
        with patch.object(worker.socket, 'gethostname', return_value='other'), \
             patch.object(worker.sp, 'check_output', side_effect=AssertionError), \
             redirect_stdout(io.StringIO()) as out:
            exec(program, {'__name__': '__main__'})
        self.assertIn('wrong hostname', json.loads(out.getvalue())['errors'][0])

    def test_missing_space_and_busy_rank(self):
        cfg = self.read_config()
        before = set(self.base.iterdir())
        cfg['data_dir'] = str(self.base / 'not-created')
        def fake(*cmd):
            if cmd[0] == 'nvidia-smi':
                return 'NVIDIA GB10' if 'name' in cmd[1] else '100'
            if cmd[0] == 'docker':
                return '{"nvidia":{}}'
            return '/dev/nvme0n1p1' if cmd[0] == 'findmnt' else ''
        with patch.object(doctor, 'LOCK', cluster.WEIGHTS, create=True), \
             patch.object(doctor.platform, 'machine', return_value='aarch64'), \
             patch.object(doctor.socket, 'gethostname', return_value=cfg['nodes'][0]['host']), \
             patch.object(doctor, 'output', side_effect=fake), \
             patch.object(doctor, 'sample', return_value={'available': 12 * worker.GIB}), \
             patch.object(doctor, 'check_rail', return_value=1500), \
             patch.object(doctor, 'check_address'), patch.object(doctor, 'shutil') as util:
            util.disk_usage.return_value.free = 200 * worker.GIB
            row = doctor.diagnose(cfg, 0)
        self.assertIn('GPU in use', row['warnings'])
        self.assertTrue(any('insufficient NVMe' in e for e in row['errors']))
        self.assertEqual(row['metrics']['download_gib'], 378.8)
        self.assertEqual(before, set(self.base.iterdir()))

    def test_mtu_warning_and_failed_rank(self):
        rows = [dict(rank=i, errors=[], warnings=[], metrics={'mtu0': 1500, 'mtu1': 1500})
                for i in range(8)]
        rows[1]['metrics']['mtu0'] = 9000
        rows[2]['errors'].append('probe failed')
        with redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(doctor.report(rows, True), 1)
        result = json.loads(buf.getvalue())
        self.assertEqual(result['failed_ranks'], 1)
        self.assertTrue(all('MTU mismatch' in row['warnings'][0] for row in result['ranks']))

    def test_inventory_override_cannot_launch(self):
        result = subprocess.run([str(ROOT / 'glm54'), 'start', '--inventory', str(EXAMPLE)],
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn('only available for doctor and plan', result.stderr)


if __name__ == '__main__':
    unittest.main()

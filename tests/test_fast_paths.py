"""CPU checks for the TP8/DCP8 fast paths, without importing CUDA or vLLM."""
import ast
from pathlib import Path
import unittest
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
PATCHES = ROOT / 'patches'


def read_definitions():
    tree = ast.parse((PATCHES / 'long8.py').read_text())
    tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    namespace = {}
    exec(compile(tree, 'long8.py', 'exec'), namespace)
    return namespace['eligible'], namespace['RowBatch']


class FastPaths(unittest.TestCase):
    def test_row_batch_guard(self):
        eligible, _ = read_definitions()

        def windows():
            return [SimpleNamespace(token_start=k, token_end=k + 256, num_reqs=1,
                                    req_start=1, max_seqlen_k=139264, pcp_deinterleave_idx=None)
                    for k in range(0, 8192, 256)]

        self.assertTrue(eligible(windows()))
        self.assertFalse(eligible([]))
        self.assertFalse(eligible(windows()[:1]))
        for key, value in [('num_reqs', 2), ('req_start', 2), ('token_start', 7),
                           ('pcp_deinterleave_idx', 0), ('max_seqlen_k', 131072)]:
            with self.subTest(key=key):
                seq = windows()
                setattr(seq[1], key, value)
                self.assertFalse(eligible(seq))
        seq = windows()
        for item in seq:
            item.max_seqlen_k = 131072
        self.assertFalse(eligible(seq))
        # The outer dispatch is intentionally stricter than the window geometry.
        diff = (PATCHES / '05-prefill-and-qkv.patch').read_text()
        self.assertIn('prefill_chunks[-1].token_end - prefill_chunks[0].token_start == 8192', diff)

    def test_row_batch_partitions(self):
        _, batch = read_definitions()
        probe = batch.__new__(batch)
        for length in (512, 1024, 1535, 1536, 2049, 8192):
            probe.begin, probe.end = 7, 7 + length
            while probe.begin < probe.end:
                stop = probe._boundary()
                self.assertTrue(512 <= stop - probe.begin <= 1535)
                probe.begin = stop
            self.assertEqual(probe.begin, probe.end)

    def test_stripe_gather_geometry(self):
        # Five full 64-column tiles per rank and a sixth on the final rank.
        # The fixed-size gather includes redundant columns on ranks 0..6.
        for rows in (3, 6):
            wire = [(row, rank * 320 + col)
                    for rank in range(8) for row in range(rows) for col in range(384)]
            for i in range(rows * 2624):
                row, col = divmod(i, 2624)
                rank = min(col // 320, 7)
                offset = (rank * rows + row) * 384 + col - rank * 320
                self.assertEqual(wire[offset], (row, col))

    def test_index_id_sentinel(self):
        # 65535 is the invalid ID on the 16-bit output path.
        for idx in (-1, 0, 1, 32767, 32768, 65534):
            word = idx & 65535
            self.assertEqual(-1 if word == 65535 else word, idx)
        # The local candidate representation reserves zero for an invalid slot.
        for a in (-1, 0, 1, 8191):
            for b in (-1, 0, 8191):
                packed = (a + 1) | ((b + 1) << 16)
                self.assertEqual(((packed & 65535) - 1, (packed >> 16) - 1), (a, b))

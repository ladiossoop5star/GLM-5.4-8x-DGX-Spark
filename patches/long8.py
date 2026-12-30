"""Coalesce only the DCP merge. The score windows, local top-k and exact keys are unchanged."""
import torch
from vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl import (
    dcp_topk_id_bits, dcp_topk_score_bits, pack_dcp_topk_candidates_cutedsl,
)
from vllm.select54 import select_rows54

def eligible(chunks):
    if not chunks:
        return False
    first = chunks[0]
    if first.max_seqlen_k <= 131072 or first.num_reqs != 1:
        return False
    start = cursor = first.token_start
    if not 512 <= chunks[-1].token_end - start <= 8192:
        return False
    for c in chunks:
        if (c.num_reqs != 1 or c.req_start != first.req_start
                or c.max_seqlen_k != first.max_seqlen_k
                or c.pcp_deinterleave_idx is not None
                or c.token_start != cursor or not 0 < c.token_end - cursor < 512):
            return False
        cursor = c.token_end
    return True

class RowBatch:
    """Consume consecutive, immutable local candidates before writing global results.
    One buffer per layer invocation. A short last group is joined to the preceding one.
    Never mix distinct requests, layers or scheduler iterations.
    """
    def __init__(self, output, begin, end, dtype, limit, rank, group):
        self.output = output[:, :2048]
        self.cursor = self.begin = begin
        self.end = end
        self.rank = rank
        self.group = group
        self.score_bits = dcp_topk_score_bits(dtype)
        self.id_bits = dcp_topk_id_bits(limit)
        self.buf = torch.empty((min(1535, end-begin), 2048, 2),
                               dtype=torch.float32, device=output.device)
        self.stop = self._boundary()

    def _boundary(self):
        return self.end if self.end-self.begin < 1536 else self.begin+1024

    def push(self, start, logits, ids):
        assert self.cursor == start and ids.shape == (logits.shape[0], 2048)
        assert start+ids.shape[0] <= self.end
        off = 0
        while off < ids.shape[0]:
            take = min(ids.shape[0]-off, self.stop-self.cursor)
            pos = self.cursor-self.begin
            sl = slice(off,off+take)
            pack_dcp_topk_candidates_cutedsl(
                logits[sl], ids[sl], self.buf[pos:pos+take], self.rank, 8, 1, None)
            self.cursor += take
            off += take
            if self.cursor == self.stop:
                select_rows54(self.buf[:self.stop-self.begin],
                              self.output[self.begin:self.stop], self.score_bits,
                              self.id_bits, self.group)
                self.begin = self.cursor
                self.stop = self._boundary()

    def finish(self):
        assert self.cursor == self.begin == self.end

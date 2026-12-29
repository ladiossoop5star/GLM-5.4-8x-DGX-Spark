"""Distribute entire indexer rows; lossless, including ties, padding and FP32 score bits."""
import torch
import torch.distributed as dist

def select_rows54(packed,topk_indices,score_bits,id_bits,group):
    from vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl import (
        stable_topk_from_gathered_candidates_cutedsl,
    )
    rows,k,pair=packed.shape
    assert k==2048 and pair==2 and packed.dtype==torch.float32 and packed.is_contiguous()
    assert topk_indices.shape==(rows,k) and topk_indices.dtype==torch.int32
    assert 512<=rows<=8192 and dist.get_world_size(group)==8
    share=(rows+7)//8
    # Give duplicate tail rows to the last worker. The padded result never enters attention.
    if rows!=8*share:
        packed=torch.cat((packed,packed[-1:].expand(8*share-rows,k,2)),dim=0)
    recv=torch.empty_like(packed)
    dist.all_to_all_single(recv,packed,group=group)
    mine=topk_indices.new_empty((share,k))
    stable_topk_from_gathered_candidates_cutedsl(
        recv.view(8,share,k,2),k,out=mine,score_bits=score_bits,id_bits=id_bits,
    )
    complete=mine.new_empty((8*share,k))
    dist.all_gather_into_tensor(complete,mine,group=group)
    topk_indices.copy_(complete[:rows])

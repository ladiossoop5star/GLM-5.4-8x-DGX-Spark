"""Chunked prefill, including mixed requests. Materialize exact FP8 rows from DCP8 in rank order.
No approximation, no new persistent KV blocks. Decode always uses sharded attention.
"""
import torch
import torch.distributed as dist
from vllm.distributed.parallel_state import get_dcp_group
from vllm.triton_utils import triton,tl
from vllm.v1.attention.ops.sm12x_sparse_mla import flash_mla_with_kvcache_sm12x
from vllm.logger import init_logger
log=init_logger('vllm.glm54.gather')
@triton.jit
def _slots(logical,physical,n,rows,ctx,block:tl.constexpr):
    i=tl.program_id(0)*block+tl.arange(0,block)
    x=tl.load(logical+i,mask=i<n,other=-1)
    a=(x%8)*rows+x//8
    tl.store(physical+i,tl.where((x>=0)&(x<ctx),a,-1),mask=i<n)
def enabled(impl,md,n):
    return (n>=128 and impl.dcp_world_size==8 and impl.pcp_world_size==1
            and impl.kv_cache_dtype=='fp8_ds_mla' and 1<=md.num_reqs<=16
            and md.num_actual_tokens==n and md.block_size==64
            and md.cp_kv_cache_interleave_size==1 and md.shardq is None
            and md.max_seq_len * md.num_reqs<=min(n*128,1000000) and md.topk_start==0
            and (md.num_reqs==1 or (md.seq_lens is not None
                 and md.req_id_per_token is not None and md.req_id_per_token.numel()>=n))
            and not torch.cuda.is_current_stream_capturing())
def gather(q,cache,logical,table,ctx,scale,group):
    # Indexer IDs are global offsets within this one request. The rank owns
    # the low three bits. The block table maps local row IDs to physical pages.
    pages=(ctx+511)//512
    assert cache.ndim==3 and cache.shape[1:]==(64,656) and table.shape[1]>=pages
    assert q.shape[1:]==(8,576) and q.dtype==torch.bfloat16 and logical.shape==(q.shape[0],2048)
    assert logical.dtype==torch.int32
    packed=cache.view(torch.uint8).index_select(0,table[0,:pages].long())
    allkv=torch.empty((pages*8,64,656),dtype=torch.uint8,device=cache.device)
    dist.all_gather_into_tensor(allkv,packed,group=group)
    logical=logical.contiguous()
    physical=torch.empty_like(logical)
    _slots[(triton.cdiv(logical.numel(),512),)](logical,physical,logical.numel(),pages*64,ctx,512)
    out,lse=flash_mla_with_kvcache_sm12x(q.contiguous().unsqueeze(0),allkv.unsqueeze(-2),physical.unsqueeze(0),scale)
    return out[0],lse[0].T
@triton.jit
def _batch_slots(logical,physical,requests,lengths,n,rows,total,bs:tl.constexpr):
    i=tl.program_id(0)*bs+tl.arange(0,bs)
    x=tl.load(logical+i,mask=i<n,other=-1)
    r=tl.load(requests+i//2048,mask=i<n,other=0).to(tl.int32)
    length=tl.load(lengths+r,mask=(i<n)&(r>=0)&(r<total),other=0)
    valid=(x>=0)&(x<length)&(x<8*rows)
    a=((x%8)*total+r)*rows+x//8
    tl.store(physical+i,tl.where(valid,a,-1),mask=i<n)
def mixed(q,cache,logical,table,ctx,scale,group,req,lens):
    # Rank-major, then request, then physical page. Never follow padded block IDs.
    pages=(ctx+511)//512
    t=q.shape[0]
    count=lens.numel()
    assert table.shape[0]>=count and table.shape[1]>=pages
    assert cache.ndim==3 and cache.shape[1:]==(64,656)
    assert q.shape[1:]==(8,576) and q.dtype==torch.bfloat16
    assert logical.shape==(t,2048) and logical.dtype==torch.int32
    lens=lens.contiguous()
    page_ids=table[:count,:pages]
    used=torch.arange(pages,device=q.device)[None,:]*512<lens[:,None]
    ids=torch.where(used,page_ids,0).reshape(-1).long()
    packed=cache.view(torch.uint8).index_select(0,ids)
    whole=torch.empty((count*pages*8,64,656),dtype=torch.uint8,device=q.device)
    dist.all_gather_into_tensor(whole,packed,group=group)
    logical=logical.contiguous()
    phys=torch.empty_like(logical)
    _batch_slots[(triton.cdiv(logical.numel(),512),)](logical,phys,req.contiguous(),lens,
        logical.numel(),pages*64,count,512)
    out,lse=flash_mla_with_kvcache_sm12x(q.contiguous().unsqueeze(0),whole.unsqueeze(-2),phys.unsqueeze(0),scale)
    return out[0],lse[0].T
def prefix(impl,md,q,cache,logical):
    group=get_dcp_group().device_group
    if md.num_reqs==1:
        log.info_once("FP8 gather T=%s ctx=%s",q.shape[0],md.max_seq_len)
        return gather(q,cache,logical,md.block_table,md.max_seq_len,impl.softmax_scale,group)
    log.info_once("Mixed FP8 gather T=%s batch=%s",q.shape[0],md.num_reqs)
    return mixed(q,cache,logical,md.block_table,md.max_seq_len,impl.softmax_scale,group,
        md.req_id_per_token[:q.shape[0]],md.seq_lens[:md.num_reqs])

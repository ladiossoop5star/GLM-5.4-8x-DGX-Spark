"""Lossless DCP8 prefill exchange. Only use ranks' common CPU bounds to select a wire format."""
import torch
import torch.distributed as dist
from vllm.triton_utils import tl,triton

@triton.jit
def _write_dense(L,E,Wire,stride,width,rows,B:tl.constexpr):
    # Length header allows exact padding even with -inf or duplicate logits.
    r=tl.program_id(0)
    b=tl.program_id(1)
    src=tl.minimum(r,rows-1)
    j=b*B+tl.arange(0,B)
    n=tl.load(E+src)
    v=tl.load(L+src*stride+j,mask=(j<n)&(j<width),other=0.)
    tl.store(Wire+r*(width+4)+j,v,mask=j<width)
    if b==0:
        tl.store(Wire+r*(width+4)+width,n.to(tl.float32))
        tl.store(Wire+r*(width+4)+width+1,0.)
        tl.store(Wire+r*(width+4)+width+2,0.)
        tl.store(Wire+r*(width+4)+width+3,0.)

@triton.jit
def _write_pairs(L,I,Wire,stride,istride,rows,B:tl.constexpr):
    r=tl.program_id(0)
    src=tl.minimum(r,rows-1)
    j=tl.program_id(1)*B+tl.arange(0,B)
    # One local id per halfword, code 0 means invalid.
    a=tl.load(I+src*istride+j)
    b=tl.load(I+src*istride+1024+j)
    x=tl.load(L+src*stride+a,mask=a>=0,other=-float("inf"))
    y=tl.load(L+src*stride+b,mask=b>=0,other=-float("inf"))
    tl.store(Wire+r*3072+j,x)
    tl.store(Wire+r*3072+1024+j,y)
    word=(a+1)|((b+1)<<16)
    tl.store(Wire+r*3072+2048+j,word.to(tl.float32,bitcast=True))

@triton.jit
def _read(Wire,P,share,width,DENSE:tl.constexpr,B:tl.constexpr):
    r=tl.program_id(0)
    rank=r//share
    j=tl.program_id(1)*B+tl.arange(0,B)
    if DENSE:
        base=Wire+r*(width+4)
        n=tl.load(base+width).to(tl.int32)
        ok=j<n
        i=j
        x=tl.load(base+j,mask=ok,other=-float("inf"))
    else:
        base=Wire+r*3072
        word=tl.load(base+2048+j%1024).to(tl.uint32,bitcast=True)
        i=((word>>((j//1024)*16))&65535).to(tl.int32)-1
        ok=i>=0
        x=tl.load(base+j)
    gid=tl.where(ok,i*8+rank,-1)
    tl.store(P+r*4096+2*j,x)
    tl.store(P+r*4096+2*j+1,gid.to(tl.float32))

@triton.jit
def _expand(S,O,stride,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    v=tl.load(S+i).to(tl.int32)&65535
    tl.store(O+i//2048*stride+i%2048,tl.where(v==65535,-1,v))

def exchange(logits,ends,idx,max_seq,score_bits,id_bits,group):
    from vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl import stable_topk_from_gathered_candidates_cutedsl
    rows,k=idx.shape
    share=(rows+7)//8
    size=8*share
    assert logits.dtype==torch.float32 and logits.stride(1)==1 and logits.shape[0]==rows
    assert k==2048 and idx.stride(1)==1 and 0<max_seq<=524280
    width=((max_seq+127)//128)*16
    dense=max_seq<=16384
    wire=logits.new_empty((size,width+4 if dense else 3072))
    if dense:
        assert ends.shape==(rows,) and ends.is_contiguous()
        _write_dense[(size,triton.cdiv(width,512))](logits,ends,wire,logits.stride(0),width,rows,512)
    else:
        _write_pairs[(size,2)](logits,idx,wire,logits.stride(0),idx.stride(0),rows,512)
    recv=torch.empty_like(wire)
    dist.all_to_all_single(recv,wire,group=group)
    packed=wire.new_empty((8,share,k,2))
    _read[(size,4)](recv,packed,share,width,dense,512)
    mine=idx.new_empty((share,k))
    stable_topk_from_gathered_candidates_cutedsl(packed,k,out=mine,score_bits=score_bits,id_bits=id_bits)
    if max_seq<=65535:
        # NCCL communicates bytes. Valid ids [0,65534] and -1 map to distinct uint16 values.
        small=mine.to(torch.int16).view(torch.uint8)
        all_ids=small.new_empty((size,2*k))
        dist.all_gather_into_tensor(all_ids,small,group=group)
        _expand[(rows*2,)](all_ids.view(torch.int16),idx,idx.stride(0),1024)
    else:
        all_ids=idx.new_empty((size,k))
        dist.all_gather_into_tensor(all_ids,mine,group=group)
        idx.copy_(all_ids[:rows])

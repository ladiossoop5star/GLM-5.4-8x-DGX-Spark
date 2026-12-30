"""Exact INT8 first projection. No change to KV or expert computation."""
import torch, triton, ctypes
import triton.language as tl
from vllm.distributed import get_tp_group
lib=ctypes.CDLL('/opt/libstripe54.so')
lib.run_stripe.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*7
lib.run_stripe.restype=ctypes.c_int

@triton.jit
def unpad(X,Y,M:tl.constexpr):
    i=tl.program_id(0)*512+tl.arange(0,512)
    col=i%2624
    rank=tl.minimum(col//320,7)
    v=tl.load(X+(rank*M+i//2624)*384+col-rank*320,i<M*2624,0)
    tl.store(Y+i,v,i<M*2624)

seen=set()
def project(layer,x):
    w=layer.weight_packed
    s=layer.weight_scale
    m=x.shape[0]
    if (w.shape!=(384,10496) or s.shape!=(48,2624) or w.dtype!=torch.int32
        or x.dtype!=torch.bfloat16 or s.dtype!=torch.bfloat16 or x.shape!=(m,6144)
        or layer.bias is not None or m not in (3,6)):
        if 'unexpected' not in seen:
            print('GLM54_STRIPE_BYPASS',w.shape,s.shape,x.shape,w.dtype,s.dtype,x.dtype,flush=True)
            seen.add('unexpected')
        return None
    group=get_tp_group()
    assert group.world_size==8 and w.is_contiguous() and s.is_contiguous() and x.is_contiguous()
    # The graph owns its lock words. No initialization or stream lifetime shared across graphs.
    work=torch.zeros(48,dtype=torch.int32,device=x.device)
    tmp=torch.empty((48,16,256),dtype=torch.float32,device=x.device)
    rank=group.rank_in_group
    if m not in seen:
        assert torch.cuda.get_device_properties(x.device).multi_processor_count==48
        print('GLM54_STRIPE_ACTIVE',m,rank,flush=True)
        seen.add(m)
    raw=torch.empty((m,2624),device=x.device,dtype=x.dtype)
    err=lib.run_stripe(rank,m,x.data_ptr(),w.data_ptr(),s.data_ptr(),raw.data_ptr(),tmp.data_ptr(),work.data_ptr(),torch.cuda.current_stream().cuda_stream)
    if err:raise RuntimeError('Marlin stripe launch failed '+str(err))
    part=raw[:,320*rank:320*rank+384].contiguous()
    full=group.all_gather(part,dim=0)
    out=torch.empty_like(raw)
    unpad[(triton.cdiv(m*2624,512),)](full,out,m)
    return out

"""Apply local R3 budgets without changing request IDs, KV, sampler, speculation or order."""
import json,time
from pathlib import Path
from policy54 import Controller
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.logger import init_logger
log=init_logger('vllm.glm54.scheduler')
class AdaptiveScheduler(AsyncScheduler):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.ctrl=Controller(json.loads(Path(__file__).with_name('policy.json').read_bytes()))
        self.last={}
        self.level=None
        self.decode_ticks=0
        self.throttle_count=0
        if not hasattr(self,'max_num_scheduled_tokens'):raise RuntimeError('scheduler API mismatch')
    def schedule(self,throttle_prefills=False):
        active=[r for r in self.running if not r.is_prefill_chunk]
        mixed=bool(active) and (len(active)<len(self.running) or bool(self.waiting))
        now=time.monotonic()
        budget=self.ctrl.select(now,mixed)
        # Keep native waiting, cancellation, prefix lookup, MTP and KV allocation.
        # The ordinary scheduler ignores the hint under capacity pressure.
        if mixed and len(active)<len(self.running) and not self.prefill_capacity_bound:
            if self.decode_ticks>0:
                throttle_prefills=True
                self.decode_ticks-=1
                self.throttle_count+=1
            else:
                self.decode_ticks=3
        else:
            self.decode_ticks=0
        saved=self.max_num_scheduled_tokens
        try:
            if mixed:
                # Preserve space for running decoders including verification rows.
                reserve=sum(1+len(getattr(r,'spec_token_ids',None) or []) for r in active)
                self.max_num_scheduled_tokens=min(saved,budget+reserve)
                if self.level!=budget:
                    log.info("Mixed decode: prefill target %d, reserved %d",budget,reserve)
                    self.level=budget
            return super().schedule(throttle_prefills=throttle_prefills)
        finally:
            self.max_num_scheduled_tokens=saved
            if len(self.last)>128:
                self.last={r.request_id:self.last[r.request_id] for r in self.running if r.request_id in self.last}
    def _update_request_with_output(self,request,new_token_ids,*a,**kw):
        result=super()._update_request_with_output(request,new_token_ids,*a,**kw)
        if result[0]:
            now=time.monotonic()
            key=request.request_id
            if key in self.last:self.ctrl.observe(now,now-self.last[key])
            self.last[key]=now
            if result[1]:self.last.pop(key,None)
        return result

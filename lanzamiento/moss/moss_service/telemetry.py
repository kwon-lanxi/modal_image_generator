"""Per-request observations. CUDA intervals are stream elapsed, not kernel sums."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import time


def utc_now():return datetime.now(timezone.utc).isoformat()


def fingerprint(configuration):return hashlib.sha256(configuration.encode()).hexdigest()


def memory():
    import torch
    if not torch.cuda.is_available():return {}
    free,total=torch.cuda.mem_get_info()
    return {"allocated_bytes":torch.cuda.memory_allocated(),"reserved_bytes":torch.cuda.memory_reserved(),
            "free_device_bytes":free,"total_device_bytes":total}


class SamplerMetrics:
    def __init__(self,model):
        self.network=model.model.diffusion_model
        self.steps=[];self.events=[];self.forward_events=[];self.forward_host=[];self.stack=[];self.handles=[]
        self.calls=0

    def __enter__(self):
        import torch
        self.cuda=torch.cuda.is_available();self.start=self.last=time.perf_counter();self.before=memory()
        if self.cuda:
            self.begin=torch.cuda.Event(enable_timing=True);self.begin.record()
        def before(module,args):
            event=None
            if self.cuda:event=torch.cuda.Event(enable_timing=True);event.record()
            self.stack.append((time.perf_counter(),event));self.calls+=1
        def after(module,args,out):
            began,event=self.stack.pop();self.forward_host.append(time.perf_counter()-began)
            if self.cuda:
                end=torch.cuda.Event(enable_timing=True);end.record();self.forward_events.append((event,end))
        self.handles.append(self.network.register_forward_pre_hook(before))
        self.handles.append(self.network.register_forward_hook(after))
        return self

    def step(self):
        import torch
        now=time.perf_counter();self.steps.append(round(now-self.last,6));self.last=now
        if self.cuda:
            event=torch.cuda.Event(enable_timing=True);event.record();self.events.append(event)
        return self.steps[-1]

    def __exit__(self,kind,error,trace):
        import torch
        for handle in self.handles:handle.remove()
        self.stats={"scope":"whole_batch","denoiser_forward_calls":self.calls,"step_wall_intervals_seconds":self.steps,
                    "forward_host_seconds":round(sum(self.forward_host),6),"memory_before":self.before,
                    "note":"CUDA event intervals include stream idle/launch gaps; these are not summed active-kernel times."}
        if kind is not None:return False
        if self.cuda:
            end=torch.cuda.Event(enable_timing=True);end.record();end.synchronize()
            previous=self.begin;intervals=[]
            for event in self.events:intervals.append(round(previous.elapsed_time(event),4));previous=event
            self.stats.update(cuda_step_intervals_ms=intervals,
                              denoiser_cuda_interval_sum_ms=round(sum(a.elapsed_time(b) for a,b in self.forward_events),4),
                              peak_reserved_bytes=torch.cuda.max_memory_reserved())
        self.stats.update(memory_after=memory(),sampling_observed_seconds=round(time.perf_counter()-self.start,6))


def precision_audit(model):
    formats=Counter();ops=Counter();full=0;patches=0
    for module in model.model.diffusion_model.modules():
        quant=getattr(module,"quant_format",None)
        if quant:formats[str(quant)]+=1
        if hasattr(module,"weight"):
            ops[type(module).__module__+"."+type(module).__qualname__]+=1
            if getattr(module,"_full_precision_mm",False):full+=1
            functions=getattr(module,"weight_function",())
            if isinstance(functions,(tuple,list,dict)) and functions:patches+=1
    return {"declared_quant_formats":dict(formats),"weight_operation_classes":dict(ops.most_common(12)),
            "full_precision_mm_modules":full,"runtime_weight_function_modules":patches,
            "note":"Module configuration audit, not proof of which CUDA kernels executed."}


def attach_lifecycle(result,configuration,request,snapshot,restore,method_entered,job_id=None):
    import torch
    dispatch=request.get("_dispatch",{})
    submitted=dispatch.get("submitted_at_utc")
    lifecycle={"configuration_fingerprint":fingerprint(configuration),"snapshot":snapshot,"post_restore":restore,
               "gpu_method_entered_at_utc":method_entered,"gpu_response_ready_at_utc":utc_now(),
               "cuda_capability":list(torch.cuda.get_device_capability()),
               "scope_note":"Pre-method wait combines scheduling, initialization/restoration and dispatch. Exact scheduler/billing times require Modal metrics."}
    if submitted:
        begin=datetime.fromisoformat(submitted);entry=datetime.fromisoformat(method_entered)
        lifecycle["submission_to_gpu_method_seconds"]=round(max(0,(entry-begin).total_seconds()),4)
        built=snapshot.get("created_at_utc")
        if built:lifecycle["snapshot_created_after_submission"]=datetime.fromisoformat(built)>=begin
    result["metadata"]["lifecycle"]=lifecycle
    print(json.dumps({"event":"gpu.lifecycle","job_id":job_id,**lifecycle}),flush=True)
    return result

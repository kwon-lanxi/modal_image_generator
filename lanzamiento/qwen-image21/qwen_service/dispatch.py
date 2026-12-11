"""CPU dispatch record enables retrieving an existing GPU call without resubmission."""
from datetime import datetime, timezone
import json
import time
import modal
from . import config
from .files import write_json
from .telemetry import fingerprint, utc_now


def generation_call(gpu_cls,settings,request,job_id,assets,loras,commit,notify=None,progress_store=None):
    configuration=json.dumps(settings,sort_keys=True,separators=(",",":"))
    path=config.MAIN/"_release"/"jobs"/job_id/"gpu_dispatch.json"
    reused=path.is_file()
    if reused:
        record=json.loads(path.read_text(encoding="utf-8"));call=modal.FunctionCall.from_id(record["call_id"])
    else:
        record={"submitted_at_utc":utc_now(),"configuration_fingerprint":fingerprint(configuration)}
        gpu_request={**request,"_dispatch":record}
        call=gpu_cls(configuration=configuration).generate.spawn(gpu_request,job_id,assets,loras)
        record["call_id"]=call.object_id;write_json(path,record);commit()
    print(json.dumps({"event":"gpu.dispatch","job_id":job_id,**record,"reused_call":reused}),flush=True)
    begin=time.perf_counter()
    while True:
        try:
            result=call.get(timeout=2 if notify else 10)
            break
        except TimeoutError:
            if notify:
                try:notify(progress_store.get(job_id,None) or {"stage":"gpu_call"})
                except Exception as exc:print(json.dumps({"event":"telegram.progress.failed","error":type(exc).__name__}))
    received=utc_now();lifecycle=result.setdefault("metadata",{}).setdefault("lifecycle",{})
    lifecycle.update(cpu_submitted_at_utc=record["submitted_at_utc"],cpu_received_at_utc=received,
                     gpu_call_id=record["call_id"],reused_call=reused,result_get_seconds=round(time.perf_counter()-begin,4))
    ready=lifecycle.get("gpu_response_ready_at_utc")
    if ready and not reused:
        lifecycle["return_path_observed_seconds"]=round(max(0,(datetime.fromisoformat(received)-datetime.fromisoformat(ready)).total_seconds()),4)
        lifecycle["return_path_note"]="Includes serialization, transfer and CPU deserialization; subject to host clock skew."
    print(json.dumps({"event":"gpu.result_received","job_id":job_id,"reused_call":reused,
                      "return_path_observed_seconds":lifecycle.get("return_path_observed_seconds")}),flush=True)
    return result

"""Durable batch staging and bounded R2 publishing. CPU only."""
import copy
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from . import config
from .files import safe_relative, write_json


def save_outputs(generated, request, job_id, log, commit, r2, directory, on_staged=None):
    from .storage import stage_result
    pixels=generated.get("batch_pixels") or [generated["pixels"]]
    if len(pixels)!=request["n"]:
        raise ValueError("La GPU devolvió un número de imágenes distinto de n")
    items=[]
    for index,(raw,seed) in enumerate(zip(pixels,request["seeds"])):
        child_id=hashlib.sha256((job_id+":"+str(index)).encode()).hexdigest()[:32] if request["n"]>1 else job_id
        child_request={**request,"n":1,"seed":seed,"seed_string":str(seed),"seeds":[seed]}
        metadata={**generated["metadata"],"batch_index":index,"batch_count":request["n"],"parent_job_id":job_id}
        if request["n"]>1:metadata["batch_timing"]=copy.deepcopy(generated["timing"])
        if metadata.get("upscale"):
            metadata["upscale"]={**metadata["upscale"],"seeds":[metadata["upscale"]["seeds"][index]]}
        child={**generated,"pixels":raw,"batch_pixels":[],"metadata":metadata,
               "timing":{k:v/request["n"] for k,v in generated["timing"].items()}}
        artifact=stage_result(child,child_request,child_id)
        items.append({"filename":artifact["image"].name,"sha256":artifact["metadata"]["sha256"]})
        log.event("persistence.progress",stage="stage_outputs",completed=index+1,total=request["n"])
    manifest={"schema":1,"job_id":job_id,"request":request,"timing":generated["timing"],"items":items,"phase":"staged"}
    write_json(directory/"outputs_manifest.json",manifest)
    started=time.perf_counter();commit();manifest["stage_commit_seconds"]=time.perf_counter()-started
    if on_staged is not None:
        on_staged()
    # Everything needed to resume uploads is durable before any external writes.
    return publish_outputs(manifest,log,commit,r2,directory)


def resume_outputs(directory,log,commit,r2):
    manifest=json.loads((directory/"outputs_manifest.json").read_text(encoding="utf-8"))
    log.event("persistence.resume",count=len(manifest["items"]),gpu_invoked=False)
    return publish_outputs(manifest,log,commit,r2,directory)


def publish_outputs(manifest,log,commit,r2,directory):
    from .storage import response
    staged=[]
    for item in manifest["items"]:
        image=safe_relative(config.MAIN/"outputs",item["filename"])
        metadata=json.loads(image.with_suffix(".json").read_text(encoding="utf-8"))
        raw=image.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=item["sha256"]:
            raise ValueError("El original guardado cambió; no se vuelve a generar automáticamente")
        staged.append((image,metadata,raw))

    def upload(index):
        image,metadata,raw=staged[index]
        began=time.perf_counter()
        if metadata["r2"].get("status")!="uploaded":
            metadata["r2"].update(r2.upload(raw,image,metadata))
        original_seconds=time.perf_counter()-began
        thumbnail_seconds=0.
        preview=metadata.get("preview")
        if preview and preview["r2"].get("status")!="uploaded":
            path=safe_relative(config.MAIN/"outputs",preview["filename"])
            thumb=path.read_bytes()
            if hashlib.sha256(thumb).hexdigest()!=preview["sha256"]:
                raise ValueError("La miniatura guardada cambió")
            start=time.perf_counter()
            preview_meta={**metadata,"filename":path.name,"original_filename":metadata["filename"],
                          "width":preview["width"],"height":preview["height"],
                          "sha256":preview["sha256"],"r2":dict(preview["r2"])}
            preview_meta.pop("preview",None)
            preview["r2"].update(r2.upload(thumb,path,preview_meta))
            thumbnail_seconds=time.perf_counter()-start
        metadata["delivery"].update(r2_original_seconds=round(original_seconds,4),r2_preview_seconds=round(thumbnail_seconds,4))
        if metadata["r2"].get("status")=="uploaded" and hasattr(r2,"update_metadata"):
            # Only a successful PUT persists this optimistic status in R2.
            metadata["r2"]["metadata_status"]="uploaded"
            metadata["r2"]["metadata_status"]=r2.update_metadata(metadata)["status"]
        return index,original_seconds,thumbnail_seconds

    begin=time.perf_counter();upload_work=0.;completed=0
    # R2Store initializes its shared client under a lock; other adapters can be
    # supplied by tests. File writes/Volume commits stay on this single thread.
    with ThreadPoolExecutor(max_workers=min(3,len(staged)),thread_name_prefix="r2-output") as pool:
        futures=[pool.submit(upload,index) for index in range(len(staged))]
        for future in as_completed(futures):
            index,original_s,preview_s=future.result()
            image,metadata,raw=staged[index]
            metadata["delivery"].update(r2_original_seconds=round(original_s,4),r2_preview_seconds=round(preview_s,4))
            upload_work+=original_s+preview_s
            write_json(image.with_suffix(".json"),metadata)
            completed+=1
            log.event("persistence.progress",stage="upload_outputs",completed=completed,total=len(staged))
    delivery={"r2_wall_seconds":round(time.perf_counter()-begin,4),"r2_work_seconds":round(upload_work,4),
              "stage_commit_seconds":round(manifest.get("stage_commit_seconds",0),4),"upload_workers":min(3,len(staged)),
              "encoding_seconds":round(sum(m["delivery"]["encoding_seconds"] for _,m,_ in staged),4),
              "thumbnail_seconds":round(sum(m["delivery"].get("thumbnail_seconds",0) for _,m,_ in staged),4)}
    results=[response(meta,raw if manifest["request"]["return_base64"] else None) for _,meta,raw in staged]
    images=[entry for result in results for entry in result["images"]]
    if len(results)>1:
        batch=[{k:v for k,v in result.items() if k!="images"} for result in results]
        result={**results[0],"task_id":manifest["job_id"],"images":images,"batch":batch,
                "seeds":manifest["request"]["seeds"],"timing":manifest["timing"],"pricing":copy.deepcopy(batch[0]["pricing"])}
        for key in ("total","method_only_total","rpc_scenario_total"):
            result["pricing"][key]=sum(entry["pricing"][key] for entry in batch)
        result["pricing"]["components"]={key:sum(entry["pricing"]["components"][key] for entry in batch) for key in batch[0]["pricing"]["components"]}
    else:result=results[0]
    result["warnings"]=list(dict.fromkeys(warning for item in results for warning in item.get("warnings",[])))
    manifest.update(phase="published",delivery_timing=delivery)
    write_json(directory/"outputs_manifest.json",manifest)
    write_json(directory/"batch_partial.json",{"images":images,"batch":result.get("batch",[])})
    start=time.perf_counter();commit();delivery["publish_commit_seconds"]=round(time.perf_counter()-start,4)
    result["delivery_timing"]=delivery
    log.event("persistence.complete",count=len(images),**delivery)
    for image in images:
        log.event("output.ready",filename=image["filename"],image_url=image["url"],volume_url=image["volume_url"],metadata_url=image["metadata_url"])
    return result

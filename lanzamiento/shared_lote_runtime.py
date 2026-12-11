"""CPU coordination and persistence for one warm GPU call per JSON lote."""
from __future__ import annotations

import copy
from datetime import datetime
import hashlib
import importlib
import json
import re
import secrets
import time
from zoneinfo import ZoneInfo

SPECS = {
    "krea_service": ("krea2", "krea2-personal-v2", "telegram_bot", "tg_logic"),
    "moss_service": ("moss", "moss-image-personal-v1", "moss_telegram", "moss_tg_logic"),
    "qwen_service": ("qwen21", "qwen-image21-personal-v1", "qwen_telegram", "qwen_tg_logic"),
}


def resolve_document(document, service):
    from shared_lote_input import parse_lote
    _, _, bot_name, logic_name = SPECS[service]
    bot = importlib.import_module(bot_name)
    contracts = importlib.import_module(service + ".contracts")
    logic = importlib.import_module(logic_name)
    return parse_lote(document, logic.parse_prompt, contracts.normalize, contracts.GenerateRequest.model_fields,
                      bot.state("get", "aliases", {}), bot.state("get", "model_aliases", {}))


def identity(settings):
    return json.dumps(settings, sort_keys=True, separators=(",", ":"))


def prepare_plan(service, payload, job_id, now=None):
    backend = importlib.import_module(service + ".backend")
    prefix, _, _, _ = SPECS[service]
    data = payload if set(payload) == {"items"} else resolve_document(payload, service)
    if not isinstance(data.get("items"), list) or not 1 <= len(data["items"]) <= 20:
        raise ValueError("El lote debe contener entre 1 y 20 prompts.")
    created = now or datetime.now(ZoneInfo("America/Argentina/Buenos_Aires"))
    path = f"{prefix}/lotes/{created:%d-%m-%Y}_{job_id[:12]}"
    tasks, used, count = [], set(), 0
    settings = None
    for index, item in enumerate(data["items"]):
        if not isinstance(item, dict) or set(item) != {"id", "payload"}:
            raise ValueError("Prompt de lote inválido.")
        identifier = item["id"]
        if not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", identifier):
            raise ValueError("id de prompt inválido.")
        if identifier in {task["id"] for task in tasks}:
            raise ValueError("Los id de prompts deben ser únicos.")
        recipe = item["payload"]
        operation = "edit" if recipe.get("input_images") else "generate"
        request, assets, loras = backend.prepare_generation(recipe, operation)
        current = request["effective_profile"]
        if settings is None:
            settings = current
        elif identity(settings) != identity(current):
            raise ValueError("Todos los prompts deben usar el mismo checkpoint, encoder, VAE y precisión. Separar modelos en distintos lotes.")
        count += request["n"]
        if count > 64:
            raise ValueError("Máximo 64 imágenes por lote JSON.")
        # Keep explicit seeds. Every automatically chosen seed is independent of
        # the lote ID, prompt text and image index, and unique across this lote.
        supplied = recipe.get("seeds") or []
        fixed_first = recipe.get("seed", 0)
        for position, seed in enumerate(request["seeds"]):
            if not supplied and not (position == 0 and fixed_first):
                while seed in used:
                    seed = secrets.randbelow(2**63 - 1) + 1
                request["seeds"][position] = seed
            used.add(seed)
        request["seed"] = request["seeds"][0]
        request["seed_string"] = str(request["seed"])
        request["return_base64"] = False
        child_id = hashlib.sha256(f"lote:{job_id}:{index}".encode()).hexdigest()[:32]
        request["_lote"] = {"job_id": job_id, "prefix": path, "prompt_id": identifier,
                            "prompt_index": index + 1, "prompt_total": len(data["items"])}
        tasks.append({"id": identifier, "job_id": child_id, "request": request, "assets": assets,
                      "loras": loras, "payload": recipe})
    return {"schema": 1, "job_id": job_id, "prefix": path, "created_at": created.isoformat(),
            "settings": settings, "tasks": tasks, "total_images": count}


def dispatch_lote(gpu_cls, settings, tasks, job_id, commit, config, notify=None, progress_store=None):
    import modal
    files = importlib.import_module(config.__package__ + ".files")
    path = config.MAIN / "_release/jobs" / job_id / "lote_dispatch.json"
    if path.is_file():
        record = json.loads(path.read_text(encoding="utf8"))
        if not record.get("call_id"):
            raise RuntimeError("Envío GPU incierto; consultar el lote antes de iniciar otra inferencia.")
        call = modal.FunctionCall.from_id(record["call_id"])
    else:
        # Record intent first: a crash across spawn/commit must never silently
        # resubmit the same GPU workload.
        record = {"status": "submitting"}
        files.write_json(path, record)
        commit()
        call = gpu_cls.with_options(timeout=3600)(configuration=identity(settings)).generate_lote.spawn(tasks, job_id)
        record.update(status="submitted", call_id=call.object_id)
        files.write_json(path, record)
        commit()
    while True:
        try:
            return call.get(timeout=2 if notify else 10)
        except TimeoutError:
            if notify:
                try:
                    notify(progress_store.get(job_id, None) or {"stage": "gpu_call"})
                except Exception as exc:
                    print(json.dumps({"event": "lote.progress.failed", "error": type(exc).__name__}), flush=True)


def manifest_path(config, job_id):
    return config.MAIN / "outputs" / ("lote_" + job_id + ".json")


def publish_manifest(config, files, r2, plan, manifest, commit):
    path = manifest_path(config, plan["job_id"])
    files.write_json(path, manifest)
    commit()
    status = r2.upload_manifest(plan["prefix"] + "/manifest.json", manifest)
    return {**status, "key": plan["prefix"] + "/manifest.json", "volume_filename": path.name}


def execute_lote(backend, payload, job_id):
    service = backend.__class__.__module__.rsplit(".", 1)[0]
    config = importlib.import_module(service + ".config")
    files = importlib.import_module(service + ".files")
    log_module = importlib.import_module(service + ".logging_utils")
    directory = config.MAIN / "_release/jobs" / job_id
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()
    status_path, result_path = directory / "status.json", directory / "result.json"
    status = json.loads(status_path.read_text(encoding="utf8")) if status_path.exists() else {}
    if status and status.get("input_hash") != digest:
        raise ValueError("Idempotency-Key ya utilizada con otra solicitud")
    if result_path.is_file():
        return json.loads(result_path.read_text(encoding="utf8"))
    log = log_module.JobLog(job_id, directory / "cpu.jsonl", sink=backend.progress_sink)
    plan_path = directory / "lote_plan.json"
    try:
        if plan_path.is_file():
            plan = json.loads(plan_path.read_text(encoding="utf8"))
        else:
            # Validate every prompt and freeze all files/seeds before GPU spawn.
            document = payload
            if set(payload) == {"url"}:
                from shared_lote_input import fetch_document
                document = fetch_document(payload["url"])
            plan = prepare_plan(service, document, job_id)
            files.write_json(plan_path, plan)
            status = {"request_id": job_id, "operation": "lote", "input_hash": digest, "status": "running"}
            files.write_json(status_path, status)
            backend.commit()
        if not manifest_path(config, job_id).is_file():
            manifest = {"schema": 1, "job_id": job_id, "prefix": plan["prefix"], "status": "running",
                        "created_at": plan["created_at"], "prompts": [
                            {"id": task["id"], "job_id": task["job_id"], "status": "pending",
                             "request": task["request"], "assets": task["assets"], "loras": task["loras"]}
                            for task in plan["tasks"]]}
            publish_manifest(config, files, backend.r2, plan, manifest, backend.commit)
        receipt = backend.generate_lote(plan["settings"], plan["tasks"], job_id)
        import modal
        results = []
        by_index = {item["index"]: item for item in receipt.get("receipts", [])}
        for index, task in enumerate(plan["tasks"]):
            child_result = config.MAIN / "_release/jobs" / task["job_id"] / "result.json"
            item = by_index.get(index, {})
            if item.get("call_id"):
                # The independent CPU sink continues if the GPU or writer exits.
                try:
                    result = modal.FunctionCall.from_id(item["call_id"]).get()
                except Exception as exc:
                    result = {"success": False, "error": type(exc).__name__, "images": []}
            elif child_result.is_file():
                result = json.loads(child_result.read_text(encoding="utf8"))
            else:
                result = {"success": False, "error": item.get("error", receipt.get("error", "NOT_EXECUTED")), "images": []}
            results.append({"id": task["id"], "job_id": task["job_id"], "request": task["request"],
                            "payload": task["payload"], "result": result})
        backend.reload()
        manifest = json.loads(manifest_path(config, job_id).read_text(encoding="utf8"))
        for entry, item in zip(manifest["prompts"], results):
            entry.update(status="done" if item["result"].get("success") else "failed", result=item["result"])
        success = all(item["result"].get("success") for item in results)
        manifest["status"] = "done" if success else "partial"
        published = publish_manifest(config, files, backend.r2, plan, manifest, backend.commit)
        result = {"success": success, "task_id": job_id, "lote": {"prefix": plan["prefix"], "manifest": published},
                  "prompts": results, "images": [image for item in results for image in item["result"].get("images", [])]}
        result["warnings"] = list(dict.fromkeys(w for item in results for w in item["result"].get("warnings", [])))
        if published.get("status") != "uploaded":
            result["warnings"].append("Manifiesto R2 pendiente; copia guardada en Volume")
        files.write_json(result_path, result)
        status.update(status="done" if success else "partial", success=success)
        return result
    except Exception as exc:
        log.event("lote.failed", error=type(exc).__name__)
        status.update(request_id=job_id, operation="lote", input_hash=digest, status="failed", error=type(exc).__name__)
        detail = str(exc) if isinstance(exc, (ValueError, FileNotFoundError)) else "Consultar el estado del lote; no reenviar inferencia automáticamente."
        return {"success": False, "task_id": job_id, "error": type(exc).__name__, "detail": detail}
    finally:
        files.write_json(status_path, status)
        backend.commit()


def persist_prompt(service, parent_id, index, task, generated, commit, progress_store):
    config = importlib.import_module(service + ".config")
    files = importlib.import_module(service + ".files")
    storage = importlib.import_module(service + ".storage")
    persistence = importlib.import_module(service + ".persistence")
    logging = importlib.import_module(service + ".logging_utils")
    _, _, bot_name, _ = SPECS[service]
    directory = config.MAIN / "_release/jobs" / task["job_id"]
    plan = json.loads((config.MAIN / "_release/jobs" / parent_id / "lote_plan.json").read_text(encoding="utf8"))
    if task != plan["tasks"][index]:
        raise ValueError("El resultado no coincide con el plan durable del lote.")
    result_path = directory / "result.json"
    r2 = storage.R2Store()
    def staged():
        progress_store.put("lote:" + task["job_id"], {"status": "staged"})
    log = logging.JobLog(task["job_id"], directory / "cpu.jsonl")
    try:
        events = generated.pop("events", [])
        if events:
            files.atomic_write(directory / "gpu.jsonl", "".join(json.dumps(event) + "\n" for event in events).encode())
        if result_path.is_file():
            result = json.loads(result_path.read_text(encoding="utf8"))
            staged()
        elif (directory / "outputs_manifest.json").is_file():
            staged()
            result = persistence.resume_outputs(directory, log, commit, r2)
        else:
            result = persistence.save_outputs(generated, task["request"], task["job_id"], log, commit, r2, directory,
                                              on_staged=staged)
        files.write_json(result_path, result)
        files.write_json(directory / "status.json", {"request_id": task["job_id"], "operation": "lote_prompt", "status": "done"})
        manifest = json.loads(manifest_path(config, parent_id).read_text(encoding="utf8"))
        manifest["prompts"][index].update(status="done", result=result)
        publish_manifest(config, files, r2, plan, manifest, commit)
        progress_store.put("lote:" + task["job_id"], {"status": "done"})
        # Only bot-originated lotes have this key. API/test lotes never send chat messages.
        context_path = config.MAIN / "_release/jobs" / parent_id / "lote_bot.json"
        if context_path.is_file():
            from shared_lote_telegram import deliver_prompt
            context = json.loads(context_path.read_text(encoding="utf8"))
            try:
                deliver_prompt(importlib.import_module(bot_name), context["bot_key"], index, task, result)
            except Exception as exc:
                log.event("lote.delivery.failed", error=type(exc).__name__)
        return result
    except Exception:
        progress_store.put("lote:" + task["job_id"], {"status": "failed"})
        raise

def retry_lote_upload(backend, job_id):
    """Republish durable originals/previews and the manifest; never invokes GPU."""
    if not isinstance(job_id, str) or not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise ValueError("job_id inválido")
    service = backend.__class__.__module__.rsplit(".", 1)[0]
    config = importlib.import_module(service + ".config")
    files = importlib.import_module(service + ".files")
    persistence = importlib.import_module(service + ".persistence")
    logging = importlib.import_module(service + ".logging_utils")
    directory = config.MAIN / "_release/jobs" / job_id
    plan = json.loads((directory / "lote_plan.json").read_text(encoding="utf8"))
    manifest = json.loads(manifest_path(config, job_id).read_text(encoding="utf8"))
    results = []
    for index, task in enumerate(plan["tasks"]):
        child = config.MAIN / "_release/jobs" / task["job_id"]
        if (child / "outputs_manifest.json").is_file():
            log = logging.JobLog(task["job_id"], child / "cpu.jsonl")
            result = persistence.resume_outputs(child, log, backend.commit, backend.r2)
            files.write_json(child / "result.json", result)
        else:
            result = {"success": False, "error": "NO_DURABLE_OUTPUTS", "images": []}
        manifest["prompts"][index].update(status="done" if result.get("success") else "failed", result=result)
        results.append({"id":task["id"], "job_id":task["job_id"], "request":task["request"],
                        "payload":task["payload"], "result":result})
    success = all(item["result"].get("success") for item in results)
    manifest["status"] = "done" if success else "partial"
    published = publish_manifest(config, files, backend.r2, plan, manifest, backend.commit)
    result = {"success":success, "task_id":job_id, "gpu_invoked":False,
              "lote":{"prefix":plan["prefix"], "manifest":published}, "prompts":results,
              "images":[image for item in results for image in item["result"].get("images", [])],
              "warnings":list(dict.fromkeys(w for item in results for w in item["result"].get("warnings", [])))}
    if published.get("status") != "uploaded":
        result["warnings"].append("Manifiesto R2 pendiente; copia guardada en Volume")
    files.write_json(directory / "result.json", result)
    backend.commit()
    return result

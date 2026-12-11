"""Small GPU-only loop. No filesystem writes, codecs, R2 or Telegram imports."""
import time
import uuid


def run_lote(engine, tasks, job_id, app_name, progress_store, publish):
    import modal
    sink = modal.Cls.from_name(app_name, "LoteSink")()
    receipts = []
    instance_id = uuid.uuid4().hex
    for index, task in enumerate(tasks):
        child_id = task["job_id"]
        def progress(event):
            publish({**event, "job_id": job_id, "prompt_index": index + 1,
                     "prompt_total": len(tasks), "prompt_id": task["id"]})
        receipt = {"index": index, "id": task["id"], "job_id": child_id}
        receipts.append(receipt)
        try:
            generated = engine.run(task["request"], child_id, task["assets"], task["loras"], progress_sink=progress)
            generated.setdefault("metadata", {})["lote_gpu_instance_id"] = instance_id
            call = sink.persist.spawn(job_id, index, task, generated)
            receipt["call_id"] = call.object_id
            del generated
            # CPU acknowledges only after all original pixels for this prompt are
            # durable. It can upload/deliver while the GPU computes the next one.
            deadline = time.monotonic() + 300
            while True:
                status = progress_store.get("lote:" + child_id, None)
                if status and status.get("status") in {"staged", "done", "failed"}:
                    break
                if time.monotonic() >= deadline:
                    # Do not enqueue an unbounded number of large pixel results.
                    return {"receipts": receipts, "error": "PERSISTENCE_ACK_TIMEOUT", "stopped_after": index}
                try:
                    call.get(timeout=1)
                    break
                except TimeoutError:
                    pass
        except Exception as exc:
            # A failed prompt does not discard previously staged results. Never
            # include provider exception text (it may contain credentials).
            receipt["error"] = type(exc).__name__
            progress({"event": "stage.failed", "stage": "sampling", "error": type(exc).__name__})
    return {"receipts": receipts}

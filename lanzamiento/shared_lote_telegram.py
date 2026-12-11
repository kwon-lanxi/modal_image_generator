"""Telegram UI shared by the three independent bots; no GPU work here."""
import copy
import uuid

from shared_lote_input import document_from_message, parse_lote


def accept_message(bot, message, parse_prompt, contracts):
    document = document_from_message(message, bot)
    if document is None:
        return False
    prepared = parse_lote(document, parse_prompt, contracts.normalize, contracts.GenerateRequest.model_fields,
                          bot.state("get", "aliases", {}), bot.state("get", "model_aliases", {}))
    draft_lote(bot, message["chat"]["id"], prepared, message.get("message_id"))
    return True


def draft_lote(bot, chat, prepared, source_message_id=None):
    key = uuid.uuid4().hex[:16]
    total = sum(item["payload"].get("n", 1) for item in prepared["items"])
    lines = [f"Lote JSON · {len(prepared['items'])} prompts · {total} imágenes",
             "Modelo cargado una vez. Semillas aleatorias por imagen salvo selección explícita."]
    for item in prepared["items"][:10]:
        lines.append(item["id"] + " · " + str(item["payload"].get("n", 1)) + " imágenes")
    message = bot.send(chat, "\n".join(lines), bot.buttons([[bot.button("Generar lote", "go:" + key),
                                                               bot.button("Descartar", "drop:" + key)]]), reply_to=source_message_id)
    bot.state("put", "job:" + key, {"status": "draft", "chat": chat, "operation": "lote", "recipe": prepared,
                                    "source_message_id": source_message_id, "confirmation_id": message["message_id"]})


def repeat_lote(bot, job, keep_seeds):
    items = []
    for item in job.get("result", {}).get("prompts", []):
        payload = copy.deepcopy(item["payload"])
        if keep_seeds:
            payload["seeds"] = list(item["request"]["seeds"])
            payload["seed"] = payload["seeds"][0]
        else:
            payload.pop("seeds", None)
            payload["seed"] = 0
        items.append({"id": item["id"], "payload": payload})
    if not items:
        items = copy.deepcopy(job["recipe"]["items"])
    draft_lote(bot, job["chat"], {"items": items}, job.get("source_message_id"))


def deliver_prompt(bot, parent_key, index, task, result):
    parent = bot.state("get", "job:" + parent_key)
    if not parent:
        return
    key = parent_key + "_" + str(index)
    previous = bot.state("get", "job:" + key)
    if previous and previous.get("status") in {"done", "delivery_unknown", "needs_review"}:
        return
    child = {"status": "result", "operation": "generate", "chat": parent["chat"], "recipe": task["payload"],
             "source_message_id": parent.get("source_message_id"), "result": result,
             "lote_label": f"{task['id']} · prompt {index + 1}/{task['request']['_lote']['prompt_total']}"}
    bot.state("put", "job:" + key, child)
    bot.deliver(key, child)


def finish_lote(bot, key, job):
    result = job["result"]
    pending = []
    for index, item in enumerate(result.get("prompts", [])):
        if not item["result"].get("success"):
            continue
        child_key = key + "_" + str(index)
        child = bot.state("get", "job:" + child_key)
        if not child:
            task = {"id": item["id"], "payload": item["payload"], "request": item["request"]}
            try:
                deliver_prompt(bot, key, index, task, item["result"])
            except Exception:
                pass
            child = bot.state("get", "job:" + child_key)
        if not child or child.get("status") != "done":
            pending.append(child_key)
    complete = sum(bool(item["result"].get("success")) for item in result.get("prompts", []))
    text = (f"Lote guardado · {complete}/{len(result.get('prompts', []))} prompts · "
            f"{len(result.get('images', []))} imágenes\n" + result["lote"]["prefix"])
    if pending:
        text += "\nHay entregas pendientes. Revisá el chat antes de reenviarlas."
    rows = [[bot.button("Repetir lote", "repeat:" + key), bot.button("Nuevas semillas", "vary:" + key)]]
    rows.extend([[bot.button("Reenviar pendiente " + str(i + 1), "deliver:" + value)] for i, value in enumerate(pending[:5])])
    rows.append([{"text": "Biblioteca", "web_app": {"url": bot.PUBLIC_URL.rstrip("/") + "/mini?tab=gallery"}}])
    if job.get("message_id"):
        bot.tg("editMessageText", chat_id=job["chat"], message_id=job["message_id"], text=text, reply_markup=bot.buttons(rows))
    else:
        bot.send(job["chat"], text, bot.buttons(rows))
    job["status"] = "done" if result.get("success") and not pending else "needs_review"
    bot.state("put", "job:" + key, job)

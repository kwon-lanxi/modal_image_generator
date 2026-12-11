"""CPU-only JSON lotes: bounded input, pinned public downloads and Telegram aliases."""
from __future__ import annotations

import http.client
import ipaddress
import json
import re
import shlex
import socket
import ssl
import time
from urllib.parse import urljoin, urlsplit

MAX_BYTES = 256 * 1024
MAX_PROMPTS = 20
MAX_IMAGES = 64


def decode_document(raw):
    if isinstance(raw, str):
        text = raw.strip()
        if text.startswith("```"):
            match = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.S | re.I)
            if not match:
                raise ValueError("El bloque debe contener solo el JSON del lote.")
            text = match[1].strip()
        raw = text.encode("utf-8")
    if not isinstance(raw, bytes) or len(raw) > MAX_BYTES:
        raise ValueError("El JSON debe ocupar como máximo 256 KiB.")

    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Campo JSON repetido: " + key)
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError("El JSON no admite NaN ni Infinity.")

    try:
        result = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=object_pairs, parse_constant=invalid_constant)
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        raise ValueError("JSON inválido; enviar un objeto con prompts y configs.") from None
    if not isinstance(result, dict):
        raise ValueError("El JSON del lote debe ser un objeto.")
    return result


def fetch_document(url, timeout=20):
    """GET without proxies/auth; validate every redirect and connect to the validated IP.

    Pinning the socket target avoids the second DNS lookup of a preflight+requests
    implementation. TLS still authenticates the original hostname via SNI.
    """
    if not isinstance(url, str) or len(url) > 4096:
        raise ValueError("Enlace JSON inválido.")
    deadline = time.monotonic() + timeout
    for _ in range(5):
        parsed = urlsplit(url)
        try:
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
        except ValueError:
            raise ValueError("Puerto de enlace inválido.") from None
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username is not None
                or parsed.password is not None or port not in {80, 443}):
            raise ValueError("Usar un enlace público HTTP/HTTPS sin credenciales, en puerto 80 o 443.")
        host = parsed.hostname.encode("idna").decode("ascii")
        try:
            addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
            ips = [ipaddress.ip_address(address[4][0]) for address in addresses]
        except (OSError, ValueError, UnicodeError):
            raise ValueError("No se pudo resolver el servidor del JSON.") from None
        if not ips or any(not ip.is_global for ip in ips):
            raise ValueError("El enlace debe apuntar a un servidor público; no se admiten redes privadas.")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ValueError("Se agotó el tiempo de descarga del JSON.")
        connection = (http.client.HTTPSConnection(host, port, timeout=min(5, remaining), context=ssl.create_default_context())
                      if parsed.scheme == "https" else http.client.HTTPConnection(host, port, timeout=min(5, remaining)))
        ip = str(ips[0])
        connection._create_connection = lambda address, timeout, source_address=None: socket.create_connection(
            (ip, port), timeout, source_address)
        try:
            connection.request("GET", (parsed.path or "/") + (("?" + parsed.query) if parsed.query else ""),
                               headers={"Accept": "application/json", "Accept-Encoding": "identity", "User-Agent": "ImageLotes/1"})
            response = connection.getresponse()
            if response.status in {301, 302, 303, 307, 308}:
                target = response.getheader("Location")
                if not target:
                    raise ValueError("Redirección del JSON sin destino.")
                url = urljoin(url, target)
                continue
            if response.status != 200:
                raise ValueError("El enlace JSON respondió HTTP " + str(response.status))
            if response.getheader("Content-Encoding", "identity").lower() != "identity":
                raise ValueError("El servidor debe entregar el JSON sin compresión HTTP.")
            raw = bytearray()
            while True:
                if time.monotonic() >= deadline:
                    raise ValueError("Se agotó el tiempo de descarga del JSON.")
                chunk = response.read(min(16384, MAX_BYTES + 1 - len(raw)))
                if not chunk:
                    break
                raw.extend(chunk)
                if len(raw) > MAX_BYTES:
                    raise ValueError("El JSON supera 256 KiB.")
            return decode_document(bytes(raw))
        except (OSError, http.client.HTTPException):
            raise ValueError("No se pudo descargar el JSON del enlace.") from None
        finally:
            connection.close()
    raise ValueError("Demasiadas redirecciones al descargar el JSON.")


def document_from_message(message, bot):
    """Return None for normal prompts/layout JSON and for non-JSON media."""
    document = message.get("document") or {}
    if str(document.get("file_name", "")).lower().endswith(".json") or document.get("mime_type") == "application/json":
        if document.get("file_size", 0) > MAX_BYTES:
            raise ValueError("El archivo JSON supera 256 KiB.")
        info = bot.tg("getFile", file_id=document["file_id"])
        path = info.get("file_path", "")
        if not path or path.startswith("/") or ".." in path.split("/") or info.get("file_size", 0) > MAX_BYTES:
            raise ValueError("Archivo JSON de Telegram inválido.")
        import requests
        from urllib.parse import quote
        response = None
        try:
            response = requests.get("https://api.telegram.org/file/bot" + bot.bot_token() + "/" + quote(path, safe="/"),
                                    stream=True, timeout=(5, 20), allow_redirects=False)
            if response.status_code != 200:
                raise ValueError("No se pudo descargar el archivo JSON de Telegram.")
            raw = bytearray()
            for chunk in response.iter_content(16384):
                raw.extend(chunk)
                if len(raw) > MAX_BYTES:
                    raise ValueError("El archivo JSON supera 256 KiB.")
            return decode_document(bytes(raw))
        except requests.RequestException:
            raise ValueError("No se pudo descargar el archivo JSON de Telegram.") from None
        finally:
            if response is not None:
                response.close()
    text = message.get("text", "").strip()
    parts = text.split(maxsplit=1)
    first, tail = (parts + ["", ""])[:2]
    command = first.split("@", 1)[0].lower()
    if command == "/lote":
        text = tail.strip()
        if not text:
            raise ValueError("Enviar /lote seguido de un JSON o enlace, o adjuntar un archivo .json.")
    if re.fullmatch(r"https?://\S+", text):
        return fetch_document(text)
    if text.startswith(("{", "```")):
        try:
            value = decode_document(text)
        except ValueError:
            if command == "/lote" or re.search(r'"prompts"\s*:', text):
                raise
            return None
        if "prompts" in value or command == "/lote":
            return value
    if command == "/lote":
        raise ValueError("El lote debe ser JSON o un enlace HTTP/HTTPS al JSON.")
    return None


FLAGS = {"model": "--model", "profile": "--profile", "steps": "--steps", "cfg": "--cfg", "n": "--n",
         "seed": "--seed", "width": "-w", "height": "-h", "negative_prompt": "--neg", "vae": "--vae",
         "sampler_name": "--sample", "scheduler": "--scheduler", "reference_resolution": "--ref"}
RENAMES = {"positive_prompt": "prompt", "unet_name": "model", "aspect_ratio": "size", "resolution_mp": "mp",
           "negative": "negative_prompt", "sampler": "sampler_name", "wight": "width", "hight": "height"}


def canonical_fields(value):
    if not isinstance(value, dict):
        raise ValueError("configs y cada prompt deben ser objetos JSON.")
    result = {}
    for key, item in value.items():
        name = RENAMES.get(key, key)
        if name in result:
            raise ValueError("Parámetro repetido: " + name)
        result[name] = item
    return result


def parse_lote(document, parse_prompt, normalize, fields, aliases, model_aliases):
    if not isinstance(document, dict) or set(document) - {"prompts", "configs", "loras"}:
        raise ValueError("El lote admite prompts, configs y loras.")
    prompts = document.get("prompts")
    if not isinstance(prompts, list) or not 1 <= len(prompts) <= MAX_PROMPTS:
        raise ValueError("El lote debe contener entre 1 y 20 prompts.")
    configs = canonical_fields(document.get("configs", {}))
    if set(configs) & {"id", "prompt", "configs", "loras"}:
        raise ValueError("El texto y el id van en prompts, no en configs.")
    common_loras = document.get("loras", {})
    if not isinstance(common_loras, dict):
        raise ValueError("loras debe ser un objeto de alias y pesos.")
    items, ids, count = [], set(), 0
    allowed = set(fields) | set(FLAGS) | {"prompt", "size", "mp", "id", "configs", "loras"}
    for index, value in enumerate(prompts):
        entry = canonical_fields({"prompt": value} if isinstance(value, str) else value)
        nested = canonical_fields(entry.pop("configs", {}))
        merged = {**configs, **nested, **entry}
        unknown = set(merged) - allowed
        if unknown or "lora" in merged:
            raise ValueError("Parámetros desconocidos o internos; usar loras con alias: " + ", ".join(sorted(unknown or {"lora"})))
        identifier = merged.pop("id", f"prompt_{index + 1:02}")
        if not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", identifier) or identifier in ids:
            raise ValueError("Cada id debe ser único, con hasta 64 letras, números, guiones o guiones bajos.")
        ids.add(identifier)
        prompt = merged.pop("prompt", None)
        literal_json = isinstance(prompt, dict)
        if literal_json:
            prompt = json.dumps(prompt, ensure_ascii=False)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Falta prompt en {identifier}.")
        per_loras = merged.pop("loras", {})
        if not isinstance(per_loras, dict):
            raise ValueError("loras debe ser un objeto de alias y pesos.")
        tokens = [prompt]
        extra = {}
        size = merged.pop("size", "1:1")
        mp = merged.pop("mp", 1.5)
        if "size" in configs or "mp" in configs or "size" in entry or "mp" in entry or "size" in nested or "mp" in nested:
            tokens.extend(("--size", shlex.quote(str(size)), shlex.quote(str(mp) + "mp")))
        for key, item in merged.items():
            if key in FLAGS:
                if isinstance(item, (dict, list, bool)) or item is None:
                    raise ValueError("Valor inválido para " + key)
                tokens.extend((FLAGS[key], shlex.quote(str(item))))
            else:
                extra[key] = item
        for name, weight in {**common_loras, **per_loras}.items():
            name = str(name).lstrip("!@")
            if name not in aliases:
                raise ValueError("No encontré la LoRA !" + name + "; revisar Biblioteca.")
            tokens.append(shlex.quote("!" + name + ":" + str(weight)))
        # The existing Telegram parser owns alias resolution and flag semantics.
        recipe = parse_prompt(" ".join(tokens), aliases, model_aliases)
        recipe.update(extra)
        if literal_json:
            recipe["positive_prompt"] = prompt
        recipe["return_base64"] = False
        checked = normalize(recipe, "edit" if recipe.get("input_images") else "generate")
        count += checked["n"]
        if count > MAX_IMAGES:
            raise ValueError("Máximo 64 imágenes por lote JSON.")
        items.append({"id": identifier, "payload": recipe})
    return {"items": items}

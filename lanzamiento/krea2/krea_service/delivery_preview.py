"""Prepare the existing Telegram JPEG format once from raw pixels, on CPU."""
import base64
import io
import json
import struct
import zlib
from datetime import datetime
from PIL import Image


def encode(result,metadata):
    channels=result.get("channels",3)
    image=Image.frombytes("RGBA" if channels==4 else "RGB",(result["width"],result["height"]),result["pixels"]).convert("RGB")
    image.thumbnail((1600,1600),Image.Resampling.LANCZOS)
    created=datetime.fromisoformat(metadata["created_at"])
    exif=Image.Exif();exif[306]=exif[36867]=created.strftime("%Y:%m:%d %H:%M:%S")
    offset=created.strftime("%z");exif[36881]=offset[:3]+":"+offset[3:]
    exif[270]="seed="+str(metadata["seed"])+"; created="+metadata["created_at"]
    text=json.dumps(metadata,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
    compressed=b"IMGGEN_ZLIB_BASE64:"+base64.b64encode(zlib.compress(text))
    exif[37510]=b"ASCII\0\0\0"+(compressed if len(compressed)<55000 else b"Full metadata in IMGGENMETA comment segments")
    buffer=io.BytesIO();image.save(buffer,"JPEG",quality=88,exif=exif)
    comments=b"";parts=[text[i:i+60000] for i in range(0,len(text),60000)]
    for index,part in enumerate(parts):
        body=f"IMGGENMETA {index+1}/{len(parts)} ".encode()+part
        comments+=b"\xff\xfe"+struct.pack(">H",len(body)+2)+body
    raw=buffer.getvalue()
    return raw[:2]+comments+raw[2:],image.size

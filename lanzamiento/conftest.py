"""Make deployment-shared modules available to local service tests."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))


import json
import struct
import pytest


@pytest.fixture
def comfy_fp8_file():
    """Minimal valid converter output, including scale and per-layer metadata."""
    def write(path):
        quant = json.dumps({"format":"float8_e4m3fn"}).encode()
        raw = b"\0" + struct.pack("<f",1.0) + quant
        header = {
            "layer.weight":{"dtype":"F8_E4M3","shape":[1],"data_offsets":[0,1]},
            "layer.weight_scale":{"dtype":"F32","shape":[1],"data_offsets":[1,5]},
            "layer.comfy_quant":{"dtype":"U8","shape":[len(quant)],"data_offsets":[5,len(raw)]}}
        encoded = json.dumps(header).encode()
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(struct.pack("<Q",len(encoded))+encoded+raw)
        return path
    return write

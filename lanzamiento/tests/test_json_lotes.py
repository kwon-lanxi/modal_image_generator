import copy
import importlib
import io
import json
from pathlib import Path
import socket
import struct
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
for folder in ("krea2", "moss", "qwen-image21"):
    sys.path.insert(0, str(ROOT / folder))

from shared_lote_input import decode_document, document_from_message, fetch_document, parse_lote, MAX_BYTES
from shared_lote_runtime import prepare_plan, persist_prompt, retry_lote_upload, dispatch_lote
from shared_lote_gpu import run_lote

SERVICES = [("krea_service", "tg_logic", "krea2"), ("moss_service", "moss_tg_logic", "moss"),
            ("qwen_service", "qwen_tg_logic", "qwen21")]


def parse(service, logic, document):
    contracts = importlib.import_module(service + ".contracts")
    return parse_lote(document, importlib.import_module(logic).parse_prompt, contracts.normalize,
                      contracts.GenerateRequest.model_fields,
                      {"photo": {"id": "loras/photo.safetensors", "weight": .8}},
                      {"custom": {"id": "diffusion_models/custom.safetensors"}})


@pytest.mark.parametrize("service,logic,prefix", SERVICES)
def test_aliases_shared_configs_and_overrides(service, logic, prefix):
    result = parse(service, logic, {"prompts": [{"id":"first", "prompt":"one"},
        {"prompt":"two", "steps":3, "n":2, "loras":{"photo":.4}}],
        "configs":{"model":"custom", "steps":2, "cfg":2, "size":"16:9"}, "loras":{"photo":.2}})
    first, second = [item["payload"] for item in result["items"]]
    assert first["unet_name"] == "diffusion_models/custom.safetensors"
    assert first["lora"] == {"loras/photo.safetensors":.2}
    assert second["lora"] == {"loras/photo.safetensors":.4}
    assert first["steps"] == 2 and second["steps"] == 3 and second["n"] == 2
    assert not first.get("seed") and not second.get("seeds")


@pytest.mark.parametrize("raw", ['{"prompts":[],"prompts":[]}', '{"cfg":NaN}', '[]', 'x', b'x'*(MAX_BYTES+1)], ids=["duplicates","nan","array","invalid","oversized"])
def test_reject_invalid_json(raw):
    with pytest.raises(ValueError): decode_document(raw)


def test_pasted_fenced_json_native_layout_and_multiline_command():
    bot = SimpleNamespace()
    assert document_from_message({"text":'```json\n{"prompts":["one"]}\n```'}, bot)["prompts"] == ["one"]
    assert document_from_message({"text":'/lote\n{"prompts":["one"]}'}, bot)["prompts"] == ["one"]
    assert document_from_message({"text":'{"scene":"native moss layout"}'}, bot) is None
    assert document_from_message({"text":'ordinary prompt --size 16:9'}, bot) is None


def test_telegram_attachment_bounded_and_token_not_in_error(monkeypatch):
    import requests
    class Response:
        status_code = 200
        def iter_content(self, n): yield b'{"prompts":["one"]}'
        def close(self): pass
    calls = []
    monkeypatch.setattr(requests, "get", lambda url, **kw: calls.append(kw) or Response())
    bot = SimpleNamespace(tg=lambda *a, **kw:{"file_path":"documents/lote.json"}, bot_token=lambda:"secret")
    assert document_from_message({"document":{"file_id":"x","file_name":"lote.json"}}, bot)["prompts"] == ["one"]
    assert calls[0]["allow_redirects"] is False and calls[0]["stream"]
    with pytest.raises(ValueError):
        document_from_message({"document":{"file_id":"x","file_name":"lote.json","file_size":MAX_BYTES+1}},bot)


@pytest.mark.parametrize("ip", ["127.0.0.1", "10.0.0.1", "169.254.169.254", "::1", "100.64.0.1"])
def test_link_blocks_private_networks(monkeypatch, ip):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw:[(2,1,6,"",(ip,443))])
    with pytest.raises(ValueError, match="público"):
        fetch_document("https://example.com/test.json")


def test_link_redirect_revalidated_and_connection_pinned(monkeypatch):
    import shared_lote_input as module
    addresses = iter(["93.184.216.34", "127.0.0.1"])
    monkeypatch.setattr(socket,"getaddrinfo",lambda *a,**k:[(2,1,6,"",(next(addresses),443))])
    created=[]
    class Connection:
        def __init__(self,*a,**kw):created.append(self)
        def request(self,*a,**kw):
            targets=[]
            monkeypatch.setattr(socket,"create_connection",lambda address,*a:targets.append(address))
            self._create_connection(("example.com",443),1)
            assert targets == [("93.184.216.34",443)]
        def getresponse(self): return SimpleNamespace(status=302,getheader=lambda key:"http://internal/test.json")
        def close(self):pass
    monkeypatch.setattr(module.http.client,"HTTPSConnection",Connection)
    with pytest.raises(ValueError,match="público"): fetch_document("https://example.com/test.json")
    assert len(created)==1


@pytest.mark.parametrize("service,logic,prefix", SERVICES)
@pytest.mark.parametrize("document", [{"prompts":[]}, {"prompts":["x"]*21},
    {"prompts":[{"id":"dup","prompt":"x"},{"id":"dup","prompt":"y"}]},
    {"prompts":["x"],"configs":{"bogus":1}}, {"prompts":["x"]*9,"configs":{"n":8}},
    {"prompts":["x"],"loras":{"unknown":1}}])
def test_lote_limits(service,logic,prefix,document):
    with pytest.raises(ValueError): parse(service,logic,document)


def install_assets(service, tmp_path, monkeypatch):
    config = importlib.import_module(service + ".config")
    monkeypatch.setattr(config,"MAIN",tmp_path)
    monkeypatch.setattr(config,"LORAS",tmp_path/"loras")
    contracts=importlib.import_module(service+".contracts")
    profile=contracts.normalize({"positive_prompt":"test"},"generate")["effective_profile"]
    for key,folder in [("model","diffusion_models"),("clip","text_encoders"),("vae","vae")]:
        name=profile[key]
        path=tmp_path/(name if "/" in name else folder+"/"+name+".safetensors")
        if not path.suffix:path=path.with_suffix(".safetensors")
        path.parent.mkdir(parents=True,exist_ok=True)
        header=json.dumps({"weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}).encode()
        path.write_bytes(struct.pack("<Q",len(header))+header+b"00")
    return config


@pytest.mark.parametrize("service,logic,prefix", SERVICES)
def test_one_gpu_call_durable_pixels_random_seeds_replay_and_upload_retry(service,logic,prefix,tmp_path,monkeypatch):
    import modal
    backend_module=importlib.import_module(service+".backend")
    config=install_assets(service,tmp_path,monkeypatch)
    storage=importlib.import_module(service+".storage")
    journal=[]; uploaded=[]; calls={}; counter=[0]; gpu_calls=[]
    class R2:
        fail=True
        def upload(self, raw, image, metadata):
            assert any(event=="commit" for event in journal)
            uploaded.append(metadata["r2"]["key"])
            return {"status":"failed" if self.fail else "uploaded"}
        def upload_manifest(self,key,document):return {"status":"failed" if self.fail else "uploaded"}
        def update_metadata(self,metadata):return {"status":"uploaded"}
    r2=R2()
    monkeypatch.setattr(storage,"R2Store",lambda:r2)
    def commit():journal.append("commit")
    class Store:
        def __init__(self):self.data={}
        def put(self,key,value):
            if value["status"]=="staged":assert journal[-1]=="commit"
            self.data[key]=value
        def get(self,key,default=None):return self.data.get(key,default)
    store=Store()
    class Call:
        def __init__(self,value):
            counter[0]+=1;self.object_id="fc-"+str(counter[0]);self.value=value;calls[self.object_id]=self
        def get(self,**kw):return self.value
    def spawn(parent,index,task,generated):
        return Call(persist_prompt(service,parent,index,task,generated,commit,store))
    monkeypatch.setattr(modal.Cls,"from_name",lambda *a:lambda:SimpleNamespace(persist=SimpleNamespace(spawn=spawn)))
    monkeypatch.setattr(modal.FunctionCall,"from_id",lambda identifier:calls[identifier])
    class Engine:
        def run(self,request,*a,**kw):
            return {"pixels":bytes([128,64,32]*4),"batch_pixels":[bytes([i,64,32]*4) for i in range(request["n"])],
                    "width":2,"height":2,"metadata":{"gpu":"NVIDIA L4","loras":[]},"timing":{"sampling":.1}}
    def generate(settings,tasks,job):
        gpu_calls.append(job)
        return run_lote(Engine(),tasks,job,"test-app",store,lambda event:None)
    backend=backend_module.Backend(commit,lambda *a:pytest.fail("single image GPU called"),generate_lote=generate)
    backend.r2=r2
    payload={"items":[{"id":"first","payload":{"positive_prompt":"one","n":3}},
                      {"id":"second","payload":{"positive_prompt":"two","n":3,"steps":2}}]}
    job="a"*32
    result=backend.execute("lote",payload,job)
    assert result["success"],result
    assert len(result["images"])==6 and gpu_calls==[job]
    seeds=[seed for item in result["prompts"] for seed in item["request"]["seeds"]]
    assert len(set(seeds))==6 and all(0<seed<2**63 for seed in seeds)
    assert result["lote"]["prefix"].startswith(prefix+"/lotes/")
    assert all(key.startswith(result["lote"]["prefix"]+"/") for key in uploaded)
    ids={item["result"]["metadata"]["generation"]["lote_gpu_instance_id"] for item in result["prompts"]}
    assert len(ids)==1
    assert backend.execute("lote",payload,job)==result and len(gpu_calls)==1
    with pytest.raises(ValueError):backend.execute("lote",{"items":[]},job)
    assert list((tmp_path/"outputs").glob("*.png"))
    r2.fail=False
    retried=retry_lote_upload(backend,job)
    assert retried["success"] and not retried["warnings"] and retried["gpu_invoked"] is False
    assert len(gpu_calls)==1
    assert [item["request"]["seeds"] for item in retried["prompts"]]==[seeds[:3],seeds[3:]]


def test_uncertain_dispatch_never_resubmits(tmp_path):
    from moss_service import config
    path=tmp_path/"_release/jobs"/("a"*32)/"lote_dispatch.json"
    path.parent.mkdir(parents=True);path.write_text('{"status":"submitting"}')
    fake=SimpleNamespace(MAIN=tmp_path,__package__="moss_service")
    with pytest.raises(RuntimeError,match="incierto"):
        dispatch_lote(None,{},[],"a"*32,lambda:None,fake)


@pytest.mark.parametrize("service,logic,prefix",SERVICES)
def test_api_lotes_auth_and_transport(service,logic,prefix,monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setenv("KREA2_API_TOKEN","x"*32)
    monkeypatch.setenv("QWEN21_API_TOKEN","x"*32)
    submitted=[]
    async def submit(*args):submitted.append(args);return "fc-test"
    async def unused(*args):pytest.fail("GPU/read not called by transport")
    app=importlib.import_module(service+".api").create_api(submit,unused,unused)
    client=TestClient(app)
    assert client.post("/lotes",json={"prompts":["one"]}).status_code==401
    headers={"Authorization":"Bearer "+"x"*32}
    assert client.post("/lotes",json={"url":"https://example.com/lote.json"},headers=headers).status_code==202
    assert submitted[0][0]=="lote"
    assert client.post("/lotes/retry-upload",json={"job_id":"a"*32},headers=headers).status_code==202
    assert submitted[-1][0]=="retry_lote_upload"

@pytest.mark.parametrize("service,logic,prefix",SERVICES)
def test_explicit_seed_replay_and_preflight_rejects_mixed_checkpoints(service,logic,prefix,tmp_path,monkeypatch):
    install_assets(service,tmp_path,monkeypatch)
    data={"items":[{"id":"one","payload":{"positive_prompt":"x","n":2,"seeds":[42,84]}},
                   {"id":"two","payload":{"positive_prompt":"y","n":2,"seed":123}}]}
    plan=prepare_plan(service,data,"b"*32)
    assert plan["tasks"][0]["request"]["seeds"]==[42,84]
    assert plan["tasks"][1]["request"]["seeds"][0]==123
    other=tmp_path/"diffusion_models/other.safetensors"
    source=next((tmp_path/"diffusion_models").glob("*.safetensors"))
    other.write_bytes(source.read_bytes())
    data["items"][1]["payload"]["unet_name"]="diffusion_models/other.safetensors"
    with pytest.raises(ValueError,match="mismo checkpoint"):prepare_plan(service,data,"c"*32)


def test_gpu_failure_continues_and_sink_failure_keeps_call_receipt(monkeypatch):
    import modal
    records=[]
    class FailedCall:
        object_id="fc-persist-failed"
        def get(self,**kw):raise RuntimeError("storage unavailable")
    monkeypatch.setattr(modal.Cls,"from_name",lambda *a:lambda:SimpleNamespace(persist=SimpleNamespace(spawn=lambda *a:FailedCall())))
    class Engine:
        def run(self,request,*a,**kw):
            records.append(request)
            if request["fail"]:raise ValueError("bad prompt")
            return {"metadata":{}}
    tasks=[{"id":str(i),"job_id":str(i),"request":{"fail":i==0},"assets":{},"loras":[]} for i in range(3)]
    result=run_lote(Engine(),tasks,"parent","app",SimpleNamespace(get=lambda *a:None),lambda e:None)
    assert len(records)==3 and len(result["receipts"])==3
    assert result["receipts"][0]["error"]=="ValueError"
    assert result["receipts"][1]["call_id"]=="fc-persist-failed"


def test_telegram_delivery_per_prompt_idempotence_and_repeat(monkeypatch):
    import shared_lote_telegram as telegram
    db={"job:parent":{"chat":1,"source_message_id":7}};delivered=[];drafts=[]
    def state(op,key,value=None):
        if op=="get":return copy.deepcopy(db.get(key,value))
        db[key]=copy.deepcopy(value)
    def deliver(key,job):
        delivered.append(job);job["status"]="done";state("put","job:"+key,job)
    bot=SimpleNamespace(state=state,deliver=deliver)
    task={"id":"portrait","payload":{"positive_prompt":"one","n":2},"request":{"seeds":[7,9],"_lote":{"prompt_total":2}}}
    result={"success":True,"images":[{},{}]}
    telegram.deliver_prompt(bot,"parent",0,task,result)
    telegram.deliver_prompt(bot,"parent",0,task,result)
    assert len(delivered)==1 and "portrait" in delivered[0]["lote_label"]
    monkeypatch.setattr(telegram,"draft_lote",lambda bot,chat,prepared,*a:drafts.append(prepared))
    job={"chat":1,"result":{"prompts":[{**task,"result":result}]}}
    telegram.repeat_lote(bot,job,True)
    assert drafts[-1]["items"][0]["payload"]["seeds"]==[7,9]
    telegram.repeat_lote(bot,job,False)
    assert drafts[-1]["items"][0]["payload"]["seed"]==0
    assert "seeds" not in drafts[-1]["items"][0]["payload"]

@pytest.mark.parametrize("module",["telegram_bot","moss_telegram","qwen_telegram"])
def test_partial_lote_repeat_button_remains_usable(module,monkeypatch):
    import shared_lote_telegram as telegram
    bot=importlib.import_module(module)
    job={"status":"needs_review","operation":"lote","chat":1,"recipe":{"items":[]},"result":{"prompts":[]}}
    monkeypatch.setattr(bot,"state",lambda *args,**kw:job)
    monkeypatch.setattr(bot,"tg",lambda *args,**kw:{})
    repeated=[]
    monkeypatch.setattr(telegram,"repeat_lote",lambda *args:repeated.append(args))
    bot.handle({"callback_query":{"id":"x","data":"repeat:parent"}})
    assert len(repeated)==1 and repeated[0][-1] is True

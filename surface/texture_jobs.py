"""Provider calls run outside the mesh lock. Each ticket owns one immutable material source."""
import base64
import hashlib

from filelock import FileLock
from . import asset
from .model import require
from .texture_source import generation_brief


def submit(state,mesh,name,brief,role,width):
    prompt=generation_brief(brief,role)
    require(0<width<=10000,"Invalid material scale in mm")
    key=hashlib.sha256(asset.canonical([name,prompt,role,width])).hexdigest()[:24]
    jobs=state.setdefault("textureJobs",{})
    if key not in jobs:
        require(name not in mesh.records and not any(j["name"]==name and j["status"]!="failed" for j in jobs.values()),
                "Choose an unused texture source name")
        jobs[key]={"name":name,"brief":brief,"prompt":prompt,"role":role,"widthMm":width,"status":"queued"}
    return {"job":key,**jobs[key]}


def accept(session,job,raw,provider,revised=""):
    item=session.add_image_bytes(raw,revised or "Generated material source",provider)
    spec=session.header()["textureJobs"][job]
    e=session.call("register_texture_source",{"name":spec["name"],"width_mm":spec["widthMm"],
        "maps":{spec["role"]:item["art"]},"job":job},provider,"generated-material-"+job+"-"+item["sha256"])
    require(e["ok"],str(e["result"]))
    return e["result"]


def generate(session,job,backend,model,cancel,transport=None):
    with FileLock(str(session.folder/("texture-"+job+".lock")),timeout=300):
        with session.lock:
            state=session.read(recent=1);spec=state["textureJobs"][job]
            if spec["status"]=="ready":return {"job":job,**spec}
            spec.update(status="generating",provider=backend);spec.pop("error",None);session.write(state)
        try:
            if backend=="codex":
                from .agent_driver import codex_path
                from .codex_transport import run_turn
                run_turn(codex_path(),session,model,cancel,spec["prompt"],texture_job=job)
            else:
                require(transport is not None,"Image generation needs a Responses transport")
                result=transport({"model":model,"input":spec["prompt"],"tools":[{"type":"image_generation"}],
                                  "tool_choice":{"type":"image_generation"}})
                item=next((v for v in result.get("output",[]) if v.get("type")=="image_generation_call" and v.get("result")),None)
                require(item is not None,"The image provider returned no bitmap")
                accept(session,job,base64.b64decode(item["result"],validate=True),"OpenAI image_generation",item.get("revised_prompt",""))
            spec=session.header()["textureJobs"][job]
            require(spec["status"]=="ready","The image provider finished without a registered bitmap")
            return {"job":job,**spec}
        except (ValueError,OSError,RuntimeError) as exc:
            with session.lock:
                state=session.read(recent=1);spec=state["textureJobs"][job]
                if spec["status"]!="ready":
                    spec.update(status="failed",error=str(exc)[:700]);session.write(state)
            raise

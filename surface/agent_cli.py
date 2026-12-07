import json
import base64
import os
from pathlib import Path
import sys
import uuid

from . import __version__, asset
from .agent import Session, TOOLS
from .importers import read_fbx, read_obj
from .model import require


def preview_data(session,event):
    if not event["ok"] or not isinstance(event["result"],dict) or "previewImage" not in event["result"]:return None
    r=event["result"]
    path=session.folder/"previews"/(r["sha256"]+".png")
    return base64.b64encode(path.read_bytes()).decode("ascii")


def commands(cmd):
    agent=cmd.add_parser("agent",help="create or drive a model-controlled Surface Studio session")
    sub=agent.add_subparsers(dest="agent_command",required=True)
    new=sub.add_parser("new");new.add_argument("asset",type=Path);new.add_argument("session",type=Path)
    new.add_argument("--task",required=True)
    sample=sub.add_parser("import-sample")
    sample.add_argument("session",type=Path);sample.add_argument("file",type=Path);sample.add_argument("--name",required=True)
    for op in ("state","tools","call","add-image","followup","run","mcp","generate-texture"):
        p=sub.add_parser(op);p.add_argument("session",type=Path)
        if op=="call":
            p.add_argument("tool");p.add_argument("--args",help="JSON file; default is UTF-8 JSON on stdin")
            p.add_argument("--actor",default="external-agent");p.add_argument("--request-id")
        if op=="add-image":
            p.add_argument("image",type=Path);p.add_argument("--description",required=True)
        if op=="followup":p.add_argument("message")
        if op=="run":
            p.add_argument("--backend",choices=("codex","openai"),default="codex")
            p.add_argument("--model",default=None)
        if op=="generate-texture":
            p.add_argument("--name",required=True);p.add_argument("--brief",required=True);p.add_argument("--width-mm",type=float,required=True)
            p.add_argument("--role",choices=("albedo","coverage"),required=True);p.add_argument("--backend",choices=("codex","openai"),default="codex")
            p.add_argument("--model")


def stdio(session, reader, writer):
    for line in reader:
        if not line.strip():continue
        rid=None
        try:
            msg=json.loads(line)
            rid=msg.get("id")
            if rid is None:continue
            method=msg.get("method");p=msg.get("params",{})
            if method=="initialize":
                version=p.get("protocolVersion")
                res={"protocolVersion":version if version in ("2024-11-05","2025-03-26","2025-06-18","2025-11-25")
                     else "2025-06-18","capabilities":{"tools":{}},
                     "serverInfo":{"name":"surface-studio","version":__version__}}
            elif method=="ping":res={}
            elif method=="tools/list":res={"tools":list(TOOLS.values())}
            elif method=="tools/call":
                args=p.get("arguments",{});event=session.call(p["name"],args,os.getenv("SURFACE_MCP_ACTOR","mcp"),uuid.uuid4().hex)
                value=event["result"];ok=event["ok"]
                if p["name"]=="generate_texture_source" and ok and args.get("execution")!="host":
                    from .texture_jobs import generate
                    from threading import Event
                    try:value=generate(session,value["job"],"codex",None,Event())
                    except (ValueError,OSError,RuntimeError) as exc:ok=False;value={"error":str(exc),"job":value["job"]}
                res={"content":[{"type":"text","text":json.dumps(value,ensure_ascii=False)}],"isError":not ok}
                img=preview_data(session,event)
                if img:res["content"].append({"type":"image","mimeType":"image/png","data":img})
            else:raise LookupError(f"Unknown method {method}")
            out={"jsonrpc":"2.0","id":rid,"result":res}
        except (ValueError,KeyError,TypeError,OSError,LookupError) as e:
            out={"jsonrpc":"2.0","id":rid,"error":{"code":-32601 if isinstance(e,LookupError) else -32602,
                                                   "message":str(e)}}
        writer.write(json.dumps(out,ensure_ascii=True)+"\n");writer.flush()


def invoke(args):
    s=Session(args.session);op=args.agent_command
    if op=="new":
        suffix=args.asset.suffix.lower()
        require(suffix in (".surfasset",".obj",".fbx"),"Unsupported input")
        mesh={".surfasset":asset.load,".obj":read_obj,".fbx":read_fbx}[suffix](args.asset)
        s=Session.create(mesh,args.session,args.task)
        return {"session":str(s.folder),"id":s.read()["id"],"revision":0}
    if op=="mcp":
        stdio(s,sys.stdin,sys.stdout);return None
    if op=="tools":return list(TOOLS.values())
    if op=="import-sample":
        import hashlib
        from io import BytesIO
        from .material_sample import load_package, save_package
        raw=args.file.read_bytes()
        value=load_package(BytesIO(raw))
        path=s.folder/"inbox"/(hashlib.sha256(raw).hexdigest()+".surfsample")
        save_package(value,path)
        return s.call("import_material_sample",{"file":path.name,"name":args.name},"local CLI")
    if op=="generate-texture":
        from threading import Event
        from .texture_jobs import generate
        from .agent_driver import api_request
        r=s.call("generate_texture_source",{"name":args.name,"brief":args.brief,"role":args.role,"width_mm":args.width_mm},"local CLI")
        require(r["ok"],str(r["result"]));model=args.model or (os.getenv("SURFACE_OPENAI_MODEL","gpt-5") if args.backend=="openai" else None)
        return generate(s,r["result"]["job"],args.backend,model,Event(),api_request)
    if op=="state":
        state=s.read()
        return {**state,"snapshot":str(s.snapshot(state["revision"]))}
    if op=="followup":
        s.followup(args.message);return {"status":"active"}
    if op=="add-image":return s.add_file(args.image,args.description)
    if op=="call":
        data=Path(args.args).read_text(encoding="utf-8-sig") if args.args else sys.stdin.buffer.read().decode("utf-8-sig")
        return s.call(args.tool,json.loads(data or "{}"),args.actor,args.request_id)
    from .agent_driver import drive
    return drive(s,args.backend,args.model)

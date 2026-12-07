"""Codex app-server client. Dynamic tool calls are executed by the active Surface Studio session."""
import json
import base64
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import tempfile
import threading
import time

from .agent import TOOLS, atomic_json
from .agent_cli import preview_data
from .model import SurfaceError, require


def run_turn(executable,session,model,cancel,prompt,*,texture_job=None):
    with tempfile.TemporaryDirectory(prefix="surface-inference-",ignore_cleanup_errors=True) as td:
        command=[executable,"app-server","--listen","stdio://"]
        for feature in ("shell_tool","unified_exec","apps","memories"):
            command.extend(["--disable",feature])
        diagnostic=Path(td)/"transport.log"
        with diagnostic.open("wb") as err:
            proc=subprocess.Popen(command,cwd=td,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,
                                  creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            queue=Queue()
            def read():
                try:
                    for line in proc.stdout:queue.put(json.loads(line))
                except (ValueError,OSError) as e:queue.put({"readerError":str(e)})
                finally:queue.put(None)
            reader=threading.Thread(target=read,daemon=True)
            reader.start()
            def send(payload):
                proc.stdin.write((json.dumps(payload,ensure_ascii=True)+"\n").encode())
                proc.stdin.flush()
            def request(id_,method,params):
                send({"id":id_,"method":method,"params":params})
            def next_message():
                while not cancel.is_set():
                    try:msg=queue.get(timeout=.25)
                    except Empty:
                        if proc.poll() is None:continue
                        msg=None
                    require(msg is not None, "Codex app-server exited: "+diagnostic.read_bytes()[-650:].decode("utf8","replace"))
                    require("readerError" not in msg,str(msg.get("readerError")))
                    return msg
                raise InterruptedError("Agent 已停止，已提交的工具结果已保存")
            def wait_response(id_):
                while True:
                    m=next_message()
                    if m.get("id")==id_ and "method" not in m:
                        require("error" not in m,str(m.get("error")))
                        return m["result"]
            final=[]; tool_calls=0; transport_events=[]; started={}
            try:
                request(1,"initialize",{"clientInfo":{"name":"surface_studio","title":"Surface Studio","version":"0.7.0"},
                                        "capabilities":{"experimentalApi":True}})
                wait_response(1);send({"method":"initialized","params":{}})
                params={"cwd":td,"ephemeral":True,"sandbox":"read-only","approvalPolicy":"never",
                        "developerInstructions":"You are the model backend of the user's Surface Studio 3D editor. "
                        "Use the surface_* dynamic tools to measure, decide and perform the user's requested edits. "
                        "These tools operate on a separate editable copy of the active model. Call surface_finish after verification.",
                        "dynamicTools":[{"type":"function","name":"surface_"+t["name"],"description":t["description"],
                                         "inputSchema":t["inputSchema"],"deferLoading":False} for t in TOOLS.values()]}
                if model:params["model"]=model
                if texture_job:
                    params["dynamicTools"]=[]
                    params["developerInstructions"]=("Use the native image_generation tool now to generate one square material bitmap "
                        "from the user brief. Return after the image is generated. The application captures the image event automatically.")
                request(2,"thread/start",params)
                started=wait_response(2)
                tid=started["thread"]["id"]
                request(3,"turn/start",{"threadId":tid,"input":[{"type":"text","text":prompt}]})
                # A tool or notification may arrive adjacent to the turn/start response.
                while True:
                    m=next_message()
                    method=m.get("method","");p=m.get("params",{})
                    if m.get("id")==3 and "error" in m and not method:
                        raise SurfaceError(str(m["error"]))
                    if method=="item/tool/call":
                        image=None
                        try:
                            tool=p["tool"].removeprefix("surface_")
                            require(tool in TOOLS,"Unknown application tool")
                            event=session.call(tool,p["arguments"],"Codex-ChatGPT",p["callId"])
                            success=event["ok"];result=event["result"]
                            if success and tool=="generate_texture_source" and p["arguments"].get("execution")!="host":
                                from .texture_jobs import generate
                                result=generate(session,result["job"],"codex",model,cancel)
                            image=preview_data(session,event)
                        except (ValueError,KeyError,OSError) as e:
                            success=False;result={"error":str(e)}
                        tool_calls+=1
                        contents=[{"type":"inputText","text":json.dumps(result,ensure_ascii=False)}]
                        if image:contents.append({"type":"inputImage","imageUrl":"data:image/png;base64,"+image})
                        send({"id":m["id"],"result":{"success":success,"contentItems":contents}})
                    elif method=="item/completed":
                        item=p.get("item",{})
                        if item.get("type")=="agentMessage" and item.get("text"):
                            final.append(item["text"])
                        if item.get("type")=="imageGeneration":
                            path=item.get("savedPath")
                            raw=None
                            if path and Path(path).is_file():raw=Path(path).read_bytes()
                            elif item.get("result") and item.get("status")!="failed":
                                raw=base64.b64decode(item["result"],validate=True)
                            if raw is not None:
                                if texture_job:
                                    from .texture_jobs import accept
                                    accept(session,texture_job,raw,"Codex image_generation",item.get("revisedPrompt",""))
                                else:session.add_image_bytes(raw,item.get("revisedPrompt") or "Codex image generation","Codex-ChatGPT")
                    elif method=="turn/completed":
                        turn=p["turn"]
                        require(turn["status"]=="completed",str(turn.get("error") or turn["status"]))
                        break
                    elif "id" in m and method:
                        send({"id":m["id"],"error":{"code":-32601,"message":"Unsupported request in this geometry workspace"}})
                    elif method=="error":
                        transport_events.append(str(p.get("error",""))[:400])
                return "\n".join(final)
            finally:
                log="texture-provider-"+texture_job+".json" if texture_job else "transport.json"
                atomic_json(session.folder/log,{"backend":"codex-app-server","model":started.get("model",model),
                            "toolCalls":tool_calls,
                            "completedAt":time.time(),"errors":transport_events[-3:]})
                try:proc.stdin.close()
                except OSError:pass
                try:proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    if os.name=="nt":
                        subprocess.run(["taskkill","/PID",str(proc.pid),"/T","/F"],capture_output=True,
                                       creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                    else:proc.terminate()
                    proc.wait(timeout=15)
                reader.join(timeout=2)

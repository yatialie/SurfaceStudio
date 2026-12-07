"""Verify the extracted distribution from a fresh directory with no workspace imports."""
import argparse
import base64
import ctypes
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from zipfile import ZipFile


def check_gui(executable,cwd,env):
    user32=ctypes.WinDLL("user32",use_last_error=True)
    callback=ctypes.WINFUNCTYPE(ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p)
    process=subprocess.Popen([str(executable)],cwd=cwd,env=env)
    found=[]
    @callback
    def inspect(hwnd,_):
        pid=ctypes.c_ulong()
        user32.GetWindowThreadProcessId(ctypes.c_void_p(hwnd),ctypes.byref(pid))
        if pid.value==process.pid:
            title=ctypes.create_unicode_buffer(256)
            user32.GetWindowTextW(ctypes.c_void_p(hwnd),title,256)
            if "Surface Studio" in title.value and "表面工坊" in title.value:
                found.append((hwnd,title.value))
        return 1
    try:
        until=time.monotonic()+35
        while not found and process.poll() is None and time.monotonic()<until:
            user32.EnumWindows(inspect,None)
            time.sleep(.1)
        if not found: raise RuntimeError(f"No desktop window for {executable}, exit {process.poll()}")
        user32.PostMessageW(ctypes.c_void_p(found[0][0]),0x0010,0,0)
        if process.wait(timeout=30)!=0: raise RuntimeError("Desktop executable failed on exit")
        return found[0][1]
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=15)


def check(archive,report,screenshot,fbx,live=False):
    env=os.environ.copy()
    env.pop("PYTHONPATH",None)
    env.pop("VIRTUAL_ENV",None)
    with tempfile.TemporaryDirectory(prefix="surface-release-",ignore_cleanup_errors=True) as td:
        cwd=Path(td)
        with ZipFile(archive) as z: z.extractall(cwd)
        package=cwd/"SurfaceStudio"
        cli=package/"surf.exe"
        def run(*args):
            p=subprocess.run([str(cli),*map(str,args)],cwd=cwd,env=env,text=True,
                             capture_output=True,timeout=360 if args[:2]==("agent","run") or args[0] in ("replay-textures","verify-studio") else 150)
            if p.returncode: raise RuntimeError(p.stderr+"\n"+p.stdout)
            return json.loads(p.stdout)
        examples=package/"examples"
        run("build",examples/"fold.surf",cwd/"fold.surfasset")
        output=run("run",examples/"sleeves.surfasset",examples/"sleeves.surf","--save",cwd/"work.surfasset")
        assert output[-1]["status"]=="ok"
        model=run("export",cwd/"work.surfasset",cwd/"work.glb","--chart","sleeveUV","--only-chart")
        assert (cwd/"work.glb").read_bytes()[:4]==b"glTF"
        ui=run("verify-studio","--screenshot",Path(screenshot).resolve())
        title=check_gui(package/"SurfaceStudio.exe",cwd,env)
        result=dict(title=title,ui=ui,exportedChartTriangles=model["triangles"])
        import hashlib
        atlas=run("unwrap",examples/"Desk-blank-030.surfasset",cwd/"prop-uv.surfasset","--resolution","1024","--gutter","4")
        assert atlas["faces"]==8384 and atlas["islands"]>1
        out=cwd/"desk.glb";run("export",examples/"Desk-PBR-030.surfasset",out,"--paint","walnut_desk_pbr")
        sha=hashlib.sha256(out.read_bytes()).hexdigest()
        check=run("export-check",examples/"Desk-PBR-030.surfasset","--paint","walnut_desk_pbr")
        assert check["passed"] and check["lightingData"]["tangents"]=="MikkTSpace"
        assert all(v[0]==v[1] for v in check["textures"].values())
        comparison_session=cwd/"comparison-session"
        run("agent","new",examples/"Desk-PBR-030.surfasset",comparison_session,"--task","Compare against a reference")
        reference=package/"validation"/"print-continuity-090"/"concept.png"
        att=run("agent","add-image",comparison_session,reference,"--description","Image comparison fixture")
        request={"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"compare_reference","arguments":
                 {"reference":att["art"],"paint":"walnut_desk_pbr","layout":"overlay","projection":"perspective",
                  "eye":[1,.4,1.7],"up":[0,1,0],"size":384}}}
        reply=subprocess.run([str(cli),"agent","mcp",str(comparison_session)],cwd=cwd,env=env,
                             input=json.dumps(request)+"\n",encoding="utf-8",capture_output=True,timeout=90,check=True)
        tool_result=json.loads(reply.stdout)["result"]
        assert not tool_result["isError"],tool_result
        img=next(item for item in tool_result["content"] if item["type"]=="image")
        assert base64.b64decode(img["data"]).startswith(b"\x89PNG")
        assert run("agent","state",comparison_session)["revision"]==0
        result["exportReview"]={"triangles":check["triangles"],"lighting":check["lightingData"],
                                "agentMcpImage":len(img["data"])}
        run("run",examples/"Desk-blank-030.surfasset",examples/"Desk-030.surf","--save",cwd/"replay.surfasset")
        run("export",cwd/"replay.surfasset",cwd/"replay.glb","--paint","walnut_desk_pbr")
        assert hashlib.sha256((cwd/"replay.glb").read_bytes()).hexdigest()==sha
        result["prop"]={"faces":atlas["faces"],"islands":atlas["islands"],"replayMatchesGLB":sha}
        run("run",examples/"Cabinet-blank-040.surfasset",examples/"Cabinet-040.surf","--save",cwd/"cabinet.surfasset")
        packaged=run("export",cwd/"cabinet.surfasset",cwd/"cabinet.glb","--paint","胡桃木与黄铜收纳柜")
        run("export",examples/"Cabinet-PBR-040.surfasset",cwd/"snapshot.glb","--paint","胡桃木与黄铜收纳柜")
        digest=hashlib.sha256((cwd/"cabinet.glb").read_bytes()).hexdigest()
        assert packaged["nodes"]>4 and digest==hashlib.sha256((cwd/"snapshot.glb").read_bytes()).hexdigest()
        base=run("export",cwd/"cabinet.surfasset",cwd/"base.glb","--paint","基础材质")
        result["intrinsic"]={"sourceFaces":packaged["sourceTriangles"],"renderCells":packaged["triangles"],
                             "nodes":packaged["nodes"],"replayMatchesGLB":digest,"baseNodes":base["nodes"]}
        run("run",examples/"Espresso-blank-050.surfasset",examples/"Espresso-050.surf","--save",cwd/"espresso.surfasset")
        machine=run("export",cwd/"espresso.surfasset",cwd/"espresso.glb","--paint","Espresso_4K_PBR")
        run("export",examples/"Espresso-PBR-050.surfasset",cwd/"espresso-original.glb","--paint","Espresso_4K_PBR")
        digest=hashlib.sha256((cwd/"espresso.glb").read_bytes()).hexdigest()
        assert machine["nodes"]>=10 and digest==hashlib.sha256((cwd/"espresso-original.glb").read_bytes()).hexdigest()
        result["hardSurface"]={"sourceFaces":machine["sourceTriangles"],"renderCells":machine["triangles"],
                               "nodes":machine["nodes"],"replayMatchesGLB":digest}
        used=examples/"Espresso-Used-060.surfasset";layer="Espresso_Workshop_Final"
        bundle=run("export-textures",used,cwd/"PBR.zip","--paint",layer)
        replay=run("replay-textures",examples/"Espresso-PBR-050.surfasset",cwd/"PBR.zip",cwd/"rebuilt.surfasset")
        run("export",cwd/"rebuilt.surfasset",cwd/"rebuilt.glb","--paint",layer)
        run("export",used,cwd/"used.glb","--paint",layer)
        digest=hashlib.sha256((cwd/"used.glb").read_bytes()).hexdigest()
        assert replay["matched"] and digest==hashlib.sha256((cwd/"rebuilt.glb").read_bytes()).hexdigest()
        result["materialStudio"]={"embeddedSources":bundle["embeddedSources"],"layers":bundle["layers"],"maps":bundle["maps"],
                                  "replayMatchesGLB":digest}
        wiped=examples/"Espresso-Wiped-070.surfasset";paint="Espresso_After_Wipe"
        bundle=run("export-textures",wiped,cwd/"cloth.zip","--paint",paint)
        replay=run("replay-textures",examples/"Espresso-PBR-050.surfasset",cwd/"cloth.zip",cwd/"cloth.surfasset")
        for source, filename in ((wiped,"snapshot-cloth.glb"),(cwd/"cloth.surfasset","replayed-cloth.glb")):
            run("export",source,cwd/filename,"--paint",paint)
        digest=hashlib.sha256((cwd/"snapshot-cloth.glb").read_bytes()).hexdigest()
        assert replay["matched"] and digest==hashlib.sha256((cwd/"replayed-cloth.glb").read_bytes()).hexdigest()
        result["cleaning"]={"layers":bundle["layers"],"maps":bundle["maps"],"replayMatchesGLB":digest}
        if (examples/"Bottle-Printed-090.surfasset").is_file():
            bottle_session=cwd/"registered-print-session"
            run("agent","new",examples/"Bottle-Prepared-090.surfasset",bottle_session,"--task","Bake and independently reopen the registered bottle print")
            def print_call(tool,args):
                path=cwd/"print-call.json";path.write_text(json.dumps(args,ensure_ascii=False),"utf8")
                return run("agent","call",bottle_session,tool,"--args",path)["result"]
            recipe=json.loads((examples/"Bottle-090.json").read_text("utf8"));label="Tide Atlas"
            baked=print_call("bake_registered_print",{"name":label,"recipe":recipe})
            verified=print_call("verify_prop",{"paint":label})
            delivery=print_call("export_glb",{"name":"Tide-Atlas","paint":label})
            assert print_call("finish",{"status":"completed","message":"Verified physical print"})["status"]=="completed"
            bottle=bottle_session/"exports"/"Tide-Atlas.glb"
            run("export",examples/"Bottle-Printed-090.surfasset",cwd/"snapshot-bottle.glb","--paint",label)
            proof=run("print-audit",examples/"Bottle-Printed-090.surfasset","--paint",label,"--glb",bottle)
            run("export-textures",examples/"Bottle-Printed-090.surfasset",cwd/"bottle.zip","--paint",label)
            restored=run("replay-textures",examples/"Bottle-blank-090.surfasset",cwd/"bottle.zip",cwd/"replayed-bottle.surfasset")
            run("export",cwd/"replayed-bottle.surfasset",cwd/"replayed-bottle.glb","--paint",label)
            hashes={hashlib.sha256(x.read_bytes()).hexdigest() for x in (bottle,cwd/"snapshot-bottle.glb",cwd/"replayed-bottle.glb")}
            assert len(hashes)==1 and proof["passed"] and restored["matched"] and verified["printCheck"]["passed"]
            result["registeredPrint"]={"textRuns":baked["textRuns"],"frames":baked["frames"],"sampling":proof["sampling"],
                                       "nodes":delivery["nodes"],"agentCompleted":True,"replayMatchesGLB":hashes.pop()}
        game=run("export",examples/"Mage-Silver-Dragon.surfasset",cwd/"textured.glb","--paint","silverEmbroidery")
        result["texturedTriangles"]=game["triangles"]
        transfer=cwd/"contract-session"
        run("agent","new",examples/"sleeves.surfasset",transfer,"--task","Check reference evidence and an open-surface turn")
        def action(name,arguments):
            argfile=cwd/"tool-input.json"
            argfile.write_text(json.dumps(arguments),encoding="utf-8")
            return run("agent","call",transfer,name,"--args",argfile)["result"]
        action("mark_landmark",dict(name="shoulder",component=1,position=[0,0,8],uncertainty=1,evidence="synthetic check"))
        plan=action("compare_arm_references",dict(name="plan",component=1,axis=[0,0,1],tip=[0,0,58],
                                                  shoulder="shoulder",evidence="synthetic check"))
        assert len(plan["references"])==3
        wrap=action("trace_from_plan",dict(name="verified",plan="plan",outward=[1,0,0],turns=1,
                                         open_seam=True,reverse_allowed=True,maximize_extent=True,evidence="check"))
        assert wrap["status"]=="ok" and wrap["sourceEdgesWelded"]==0 and wrap["crossSeamJumps"]==0
        result["openStrip"]={"measuredTurns":wrap["measuredTurns"],"sourceEdgesWelded":wrap["sourceEdgesWelded"],
                             "referenceCount":len(plan["references"])}
        if live:
            session=cwd/"live-session"
            run("agent","new",examples/"pleated.surfasset",session,"--task",
                "这是简单的袖筒试件。请先观察几何，在中部选一个足够宽的轴向区段绕一圈。"
                "本次没有外部图片，请自己用 draw_brush 设计双色几何绣纹，在 256 像素母版上绘制，"
                "调用 verify_paint，导出带纹样的完整 GLB 后再结束。")
            inference=run("agent","run",session,"--backend","codex")
            assert inference["status"]=="completed"
            events=run("agent","state",session)["events"]
            assert any(e["ok"] and e["actor"]=="Codex-ChatGPT" and e["tool"] in ("inspect_mesh","run_surface") for e in events)
            used={e["tool"] for e in events if e["ok"]}
            assert {"draw_brush","trace_band","paint_surface","verify_paint","export_glb","finish"}<=used,used
            assert any(f.read_bytes()[:4]==b"glTF" for f in (session/"exports").glob("*.glb"))
            result["liveModel"]={"toolCalls":inference["toolCalls"],"tools":sorted(used),"answer":inference["message"]}
        if fbx:
            imported=run("import",Path(fbx).resolve(),cwd/"real.surfasset")
            result["realFBXTriangles"]=imported["triangles"]
            assert run("run",cwd/"real.surfasset",examples/"arm-band.surf")[-1]["status"]=="ok"
        Path(report).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
        print(json.dumps(result,ensure_ascii=True))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("--report",default="validation/portable.json")
    p.add_argument("--screenshot",default="validation/studio.png")
    p.add_argument("--fbx")
    p.add_argument("--live-model",action="store_true")
    args=p.parse_args()
    check(args.archive,args.report,args.screenshot,args.fbx,args.live_model)

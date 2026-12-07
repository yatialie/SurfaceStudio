"""Model transports. The desktop, external host and API all dispatch the same tools."""
import base64
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.request

from filelock import FileLock, Timeout

from .agent import TOOLS
from .material import normalize_image
from .model import SurfaceError, require


INSTRUCTIONS = """You are the working artist and geometry analyst for Surface Studio. Carry out the user's task.
For exact wording, serials, arrows or continuous bottle labels, use bake_registered_print. Keep exact glyphs as text
in a physical master. Use plane registration for edge/point/part alignment or a measured cylinder for a 360-degree design.
Define the intended runtime mip, protect important text, check inspect_print_mips and verify_prop, then export the verified GLB.
For photo-matched surfaces (including plaster, wall paint, wood, terrazzo and steel), register_material_sample with physical dimensions,
image corners and labelled wear/shadow/highlight/protection, or import an existing sample. bake_sample_material binds samples to arbitrary
regions or height bands; add finer physical samples in detail mode. review_material_sample, capture_unreal_material and compare_material_capture
return repeatable image evidence. choose_material_trial records the chosen roughness; rebake and verify/export the current result.
For procedural used or damaged props choose plan_prop_output(weathered). Read inspect_material_project first and reuse
named recipes. For a dried liquid use split_dried_deposit, then replace the template in the bake order with its film, rim and grains.
For cleaning use set_wipe_pass to address earlier removable layers by name, selecting independent removal fractions.
Place passes after their named targets and before later new deposits. A disabled pass must reveal the pre-cleaned state.
For all material authoring reuse
the named clean PBR and its named part/finish selections. A photo or mask source is reusable input, never a lit view of the object.
When adding wear to an already assembled prop, new reference/target regions are mask-only by default. Keep their
export_node false, including run_surface selections. Set it true only for a real new part that should move independently.
generate_texture_source runs the connected image generator. Inspect returned sources; if a matching source is already embedded, use it.
On a textured object author set_material_layer records with distinct physical effects, real target names, mm size, seeded coverage
and the appropriate roughness, metallic and signed relief. A chip cuts through a coating, coffee or chalk deposits accumulate on steel,
oil and grip polish change roughness, and scratches have width_mm. A "finish" source layer should cover an appropriate finish
with retained material color, while dirty masks should be localized. Use beneath plus named source parts to locate spill zones.
Preserve the print by default. Use bake_material_stack on the CLEAN paint with an ordered list (substrate variation first, then
cuts, then dirt/oil), then verify_prop and preview_material_object with compare_to and a local layer close-up. Revise weak or
overdone masks with tune_material_layer and rebake from clean. Export BOTH the GLB and export_texture_set before finish.
When a reference image is attached, use texture_catalog for its art ID and compare_reference during geometry or material work.
Try more than one camera when warranted, then adjust pose, crop or named region to inspect details. With transparent references,
silhouette measurements are alignment evidence only. Use check_model_export to resolve PBR delivery problems before export_glb.
For manufactured appliances, machinery and tools, inspect the geometry, then bind named part instances and their
actual parent assemblies. Distinguish material subregions from independently movable parts (export_node=false).
Use bake_hard_surface to author your own finish recipes for body coatings, brushed metal, polymers and rubber.
Choose the material visible at the surface: intact paint on metal is dielectric. Match the physical scale and
roughness to the brief. A planar graphic uses place_panel_print, not an edge course. Choose the actual outward and
up directions and a normalized location within a measured planar face. If blocked, measure a different location on
the requested part. Pass the panel name as course to unwrap_prop, draw your own transparent vector-stroke graphic
with draw_brush, use its returned art ID with bake_hard_surface, verify_prop and export_glb. For marks report
printCheck at the requested runtime mip. Preserve the independent base PBR if the mark cannot be placed.
For an object delivery, first call plan_prop_output with base or decorated to declare the requested product.
If a required ornament cannot be placed, complete the independent work. Unwrap without a mark, then use
bake_hard_surface without panel/art for industrial recipes or paint_prop_base for wooden furniture. Verify, export and finish partial.
If two selected pieces of one top have an abutting lip, try trace_prop_edge with contact=true after the native path fails.
It verifies both separate edge chains across the full width. A sharp 90-degree edge has no bevel and needs base-only delivery.
For a valid feature give unwrap_prop its course, target_size (typically 1024), feature_mm (e.g. 1 mm for an
8 mm motif), and min_texels (usually 3). Check sampling.budgetMet and the filtered mipCheck in verify_prop.
Bind each drawer before its handle and pass the drawer's name as parent on bind_prop_part when the pairing is clear.
The full GLB exposes movable named part nodes. Cite only the recorded product and actual exported file.
For furniture and other props use inspect_prop to look at anonymous measured pieces or facets. Infer the
working frame and each requested instance from the assembly. Bind each requested semantic instance separately
with bind_prop_part and observable evidence; use the roles tabletop, drawer, and handle when appropriate.
For a graphic over a lip, trace_prop_edge measures the real bevel and both sides of the ribbon. Use physical
units and a front drop within the measured edge thickness. unwrap_prop builds UVs for every face, draw_brush
creates your own tile, and paint_prop bakes the entire material. A thinner-than-pixel detail may need a higher
resolution. For thin ornament, unwrap at 4096 after tracing, passing the course and a moderate detail-density boost.
Plan the wood grain as an artist would for each board. In particular a deep drawer box may have a sideways-grained
front veneer: select_facing with the drawer's observed outward direction and assign its wood layer a physical grain
vector along the front board's long edge. Model the tile with a legible repeating central motif. Use verify_prop and export_glb for the final result. Anatomical instructions below apply only to
character tasks. Read only the active anonymous geometry through these tools; never use author labels or other files.
Use the surface tools to inspect the actual current mesh, choose your own hypotheses and tools, observe results,
revise failures, make the requested edits and verify them. The platform supplies measurements, not anatomy.
Read component summaries, then gather targeted profiles or area-weighted sample_geometry when needed. Avoid paging
through a whole mesh face by face: it adds context without resolving label ambiguity. For a plausible but uncertain
elbow estimate, record the uncertainty and keep the endpoint on its proximal side while still covering the upper arm.
Pass that recorded elbow as terminal_landmark to trace_band. Check plausible shoulder–wrist proportions against
any local narrowing; wrist and cuff are separate hypotheses. For an embedded rounded limb root, compare fit_sphere
on the proximal cap with the exposed garment contact. The latter may be displaced substantially from the pivot.
For a shoulder-to-upper-arm design, identify the actual end of the hand/fingers (which can be on another object),
mark the proximal shoulder pivot, then use compare_arm_references and trace_from_plan. These tools provide measured
external proportions and a resolution-aware proximal interval. Report disagreement with the shape, never call an
estimate ground truth. The brief is to paint the underlying limb even where another surface partially covers it:
the farthest point on one hand component can be a thumb rather than the actual distal envelope. inspect_hand_reach
checks separate fingers and compares reflected geometry. compare_arm_references uses that correction when supported.
do not move the start to a garment contact or to the first globally visible ring. Use the plan's proposed limits
unless you have stronger evidence. A disconnected open strip is not a complete turn. If no admissible physical
route exists, report the blocking evidence or request a point; do not substitute the wrist or a tiny ring.
On a verified single slit with coincident boundary lips, a spiral is an open curve: it can travel from one side
to the other via the entire interior without ever crossing the slit. Try trace_from_plan(open_seam=true,
reverse_allowed=true) for that case. The original surface stays disconnected across the cut.
For a brief asking to cover the upper arm from the shoulder to above the elbow, use maximize_extent=true on
trace_from_plan and the appropriate recorded terminal constraint. This checks actual paths over alternative legal
windows instead of stopping as soon as the minimum coverage is reached. Verify the full-width motif afterwards.
Never certify semantic accuracy just from a valid chart.
Use only this session's surface tools for model data. Do not consult external ground truth or project files.
For anatomical questions reason about the whole character, sidedness, shoulder–elbow–wrist proportions,
paired limbs and garment-vs-body ambiguity. Mark landmark evidence and uncertainty. A sleeve's narrowest
cross-section alone cannot establish an elbow. Respect requested coverage; avoid trivially short traces.
trace_band uses a broader support for the chart and exact station limits for both the route and paint.
Model coordinates and numbers in earlier observations belong only to the current asset.
When drawing, use an available artwork or generate one. You can create original artwork with draw_brush by
designing normalized polylines and filled shapes. If a native image generation tool produced a PNG, register
its returned generated_images path with attach_art. request_art alone is not a finished drawing. Follow with
paint_surface, verify its inkStationRange, and export_glb when a usable model is requested. Tool failures are
observations; correct the arguments or report ambiguity. Before ending, call finish with the actual result.
Use the user's language. The assistant makes the decisions; the tool executor supplies geometric evidence."""


def instructions(session):
    state=session.read(recent=12)
    history=[{k:e[k] for k in ("tool","ok","result")} for e in state["events"][-12:]]
    return (INSTRUCTIONS+"\nSession data (JSON):\n"+json.dumps({
        "task":state["task"],"messages":state["messages"][-8:],"available_art":state["art"],
        "recent_tools":history},ensure_ascii=False)[:36000])


def codex_path():
    chosen=os.getenv("SURFACE_CODEX_EXECUTABLE") or shutil.which("codex.exe") or shutil.which("codex")
    if chosen:return chosen
    if sys.platform=="win32":
        ps=shutil.which("powershell.exe")
        if ps:
            probe=subprocess.run([ps,"-NoProfile","-NonInteractive","-Command",
                "(Get-AppxPackage -Name OpenAI.Codex | Select-Object -First 1).InstallLocation"],
                capture_output=True,text=True,timeout=15,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            if probe.stdout.strip():
                path=Path(probe.stdout.strip())/"app/resources/codex.exe"
                if path.is_file():return str(path)
        for d in sorted((Path(os.environ.get("ProgramFiles","C:/Program Files"))/"WindowsApps").glob("OpenAI.Codex_*"),
                        reverse=True):
            p=d/"app"/"resources"/"codex.exe"
            if p.is_file():return str(p)
    raise SurfaceError("未找到 Codex CLI。可设置 SURFACE_CODEX_EXECUTABLE，或使用 OpenAI API / 外部 MCP。")


def mcp_command(session):
    if getattr(sys,"frozen",False):
        return str(Path(sys.executable).with_name("surf.exe")),["agent","mcp",str(session.folder)],str(session.folder)
    return sys.executable,["-m","surface","agent","mcp",str(session.folder)],str(Path(__file__).resolve().parents[1])


def local_model(session,model,cancel):
    from .codex_transport import run_turn
    return run_turn(codex_path(),session,model,cancel,instructions(session))


def api_request(body):
    key=os.getenv("OPENAI_API_KEY")
    require(key,"OpenAI API 模式需要 OPENAI_API_KEY；本机 Codex 模式可使用已有登录。")
    req=urllib.request.Request("https://api.openai.com/v1/responses",data=json.dumps(body).encode(),
                               headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(req,timeout=240) as response:return json.load(response)
    except urllib.error.HTTPError as e:
        raise SurfaceError(f"OpenAI API {e.code}: "+e.read(1200).decode("utf-8","replace")) from e


def api_model(session,model,cancel,transport=api_request):
    specs=[{"type":"function","name":t["name"],"description":t["description"],"parameters":t["inputSchema"],
            "strict":False} for t in TOOLS.values()]
    specs.append({"type":"image_generation"})
    message=[{"role":"user","content":instructions(session)}]
    previous=None
    while not cancel.is_set():
        body={"model":model or os.getenv("SURFACE_OPENAI_MODEL","gpt-5"),"tools":specs,"input":message,
              "instructions":INSTRUCTIONS,"parallel_tool_calls":False}
        if previous:body["previous_response_id"]=previous
        result=transport(body);previous=result["id"]
        if cancel.is_set():break
        message=[];final=[]
        for item in result.get("output",[]):
            if item["type"]=="function_call":
                event=session.call(item["name"],json.loads(item["arguments"]),"OpenAI-Responses",item["call_id"])
                from .agent_cli import preview_data
                ok=event["ok"];value=event["result"]
                if ok and item["name"]=="generate_texture_source" and event["arguments"].get("execution")!="host":
                    from .texture_jobs import generate
                    try:value=generate(session,value["job"],"responses",body["model"],cancel,transport)
                    except (ValueError,OSError,RuntimeError) as exc:ok=False;value={"error":str(exc),"job":value["job"]}
                content=json.dumps({"ok":ok,"result":value},ensure_ascii=False)
                img=preview_data(session,event)
                if img:content=[{"type":"input_text","text":content},{"type":"input_image","image_url":"data:image/png;base64,"+img}]
                message.append({"type":"function_call_output","call_id":item["call_id"],"output":content})
            elif item["type"]=="image_generation_call" and item.get("result"):
                raw=normalize_image(base64.b64decode(item["result"],validate=True))
                with session.lock:
                    state=session.read(recent=1)
                    art=session._add_art(state,raw,item.get("revised_prompt") or "Generated for this task")
                    session.event(state,"OpenAI-Responses","generated_art",{},art,True,item.get("id"))
                    session.write(state)
                message.append({"role":"user","content":"Generated PNG registered by the platform: "+json.dumps(art)})
            elif item["type"]=="message":
                final.extend(c.get("text","") for c in item.get("content",[]) if c.get("type")=="output_text")
        if session.header()["status"]!="active":return "\n".join(final)
        if not message:return "\n".join(final)
    raise InterruptedError("Agent 已停止")


def drive(session,backend="codex",model=None,cancel=None):
    cancel=cancel or threading.Event()
    try:
        with FileLock(str(session.folder/".model-run.lock"),timeout=0):
            before=session.read()
            require(before["status"]=="active","会话已结束，请先发送后续任务")
            reply=(local_model(session,model,cancel) if backend=="codex" else api_model(session,model,cancel))
            state=session.read()
            calls=state["events"][len(before["events"]):]
            require(any(e["ok"] and e["tool"]!="finish" for e in calls),
                    "模型没有成功调用平台工具。"+reply[-500:])
            if state["status"]=="active":
                event=session.call("finish",{"status":"needs_input","message":reply or "模型未完成任务，请继续。"},
                                   "model-runner")
                state=session.read()
            return {"status":state["status"],"message":state["messages"][-1]["text"],"delivery":state.get("outcome",{}).get("delivery"),"textureSet":state.get("outcome",{}).get("textureSet"),
                    "toolCalls":len(calls),"revision":state["revision"],"asset":str(session.snapshot(state["revision"]))}
    except Timeout as e:
        raise SurfaceError("已存在正在处理此会话的模型") from e

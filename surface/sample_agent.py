"""Agent-facing material sample operations. Desktop and agents share the material implementation."""

import hashlib

from .material import png
from .material_sample import CHANNELS, FULL, KIND, PRESETS, RANGES, ZONES, create, load_package, save_package, summary, tune
from .model import require


READ_TOOLS = {"review_material_sample","compare_material_capture","capture_unreal_material","inspect_texel_density"}
TOOLS = READ_TOOLS | {"register_material_sample","tune_material_sample","choose_material_trial",
                      "export_material_sample","import_material_sample","bake_sample_material","build_metric_atlas"}


def register(tool, obj):
    s, n, i = ({"type":k} for k in ("string","number","integer"))
    def array(item):
        return {"type":"array","items":item}
    vec = array(n)
    tiers = {"type":"object", "additionalProperties":{"type":"integer","minimum":1,"maximum":3}}
    precision = obj({"rates":array(i),"defaultTier":i,"groups":tiers,"components":tiers,"regions":tiers,
                     "maxSize":i,"gutter":i})
    tool("build_metric_atlas","Allocate UVs in real px/m across three tiers. Assign tiers by source group, connected component or named region. Saves only when every surface fits.",
         {"name":s,"precision":precision},("name",))
    tool("inspect_texel_density","Measure physical size and actual per-surface texels/metre on a saved atlas. Without a chart, preview a new three-tier allocation.",
         {"chart":s,"precision":precision,"revision":i})
    polygon = array(vec)
    params = obj({**dict.fromkeys(RANGES,n),"tint":s})
    zone = obj({"role":{"type":"string","enum":list(ZONES)},"points":polygon},["role","points"])
    tool("register_material_sample","Rectify four clockwise photo corners (normalized x,y, starting top-left). Record width and height in mm, "
         "intact material, true wear, excluded shadows/highlights and protected markings. Optional aligned maps use attached art IDs; normals are OpenGL. "
         "The portable sample belongs to the project independently of face IDs.",
         {"name":s,"reference":s,"quad":polygon,"size_mm":vec,"preset":{"type":"string","enum":list(PRESETS)},
          "zones":array(zone),"params":params,"evidence":{"type":"string","enum":["scene","closeup","scan","inferred"]},
          "description":s,"maps":obj(dict.fromkeys(CHANNELS,s)),"max_size":i},("name","reference","quad","size_mm","preset"))
    tool("tune_material_sample","Change specified parameters of a registered sample, retaining the original photographic evidence. Re-bake dependent paints to update exports.",
         {"sample":s,"params":params,"size_mm":vec},("sample","params"))
    tool("choose_material_trial","Commit an actually reviewed roughness candidate to the portable recipe with its original revision and lighting evidence.",
         {"sample":s,"review":s,"roughness":n},("sample","review","roughness"))
    tool("export_material_sample","Write a self-contained .surfsample to the session exports directory for reuse on different meshes.",
         {"sample":s,"name":s},("sample",))
    tool("import_material_sample","Load a portable .surfsample file from this session's inbox, independently of its source model.",
         {"name":s,"file":s},("name","file"))
    fields = {"sample":s,"region":s,"u_axis":vec,"v_axis":vec,"origin_mm":vec,"phase_mm":vec,"seed":i,
              "wear_mode":{"type":"string","enum":["placed","repeat","none"]},"wear_positions":array(vec),
              "height_band_mm":vec,"height_axis":vec,"feather_mm":n,"mode":{"type":"string","enum":["surface","detail"]},"strength":n}
    tool("bake_sample_material","Apply ordered sample bindings to named face regions or * (whole model) in physical millimetres. "
         "Later bindings override earlier ones. Independent height bands allow plaster, dado and skirting on one wall; "
         "wear_positions are relative to region bounds. A detail layer overlays fine colour, roughness variation and normals while preserving the substrate colour and metalness. Supply a base paint to preserve other surfaces, or use an automatic atlas.",
         {"name":s,"bindings":array(obj(fields,["sample"])),"base":s,"chart":s,"resolution":i,"precision":precision},("name","bindings"))
    tool("review_material_sample","Inspect current or historical sample roughness candidates in neutral and grazing light. Returns a PNG and per-region display measurements.",
         {"sample":s,"candidates":vec,"revision":i},("sample",))
    tool("compare_material_capture","Rectify a matching patch of an attached game render to the reference sample. Reports intact/worn colour, fine contrast and display brightness.",
         {"sample":s,"candidate":s,"quad":polygon,"revision":i},("sample","candidate","quad"))
    tool("capture_unreal_material","Use the configured local Unreal MCP server. Without a camera, import the actual sample PBR into a temporary UE "
         "test fixture under two fixed lights. With a camera, capture the currently open scene and compare the named sample to quad in that camera. "
         "Camera mode measures the existing level. Returns a real UE image and capture settings.",
         {"sample":s,"candidates":vec,"camera":s,"quad":polygon,"size":array(i),"exposure_ev":n,"revision":i},("sample",))


def selected(sample, report, roughness):
    require(report.get("referenceDigest")==sample["digest"],"The sample changed after this comparison")
    values=[x["roughness"] for x in report.get("candidates",[])]
    require(roughness in values,"Choose a roughness from the reviewed candidates")
    result=tune(sample,{"roughness":roughness})
    from .material_sample import assemble
    info={k:v for k,v in summary(result).items() if k not in ("hashes","digest")}
    info["selection"]={k:report[k] for k in ("renderer","referenceDigest","lighting","revision","sha256","capture") if k in report}
    info["selection"]["roughness"]=roughness
    return assemble(info,result["media"])


def dispatch(session, state, key, args, record):
    from .agent import name_of
    from . import asset
    from .sample_bake import bake
    from .sample_review import compare_capture, review
    model = session.mesh
    revision = args.get("revision",state["revision"])
    if key in READ_TOOLS and revision != state["revision"]:
        require(0 <= revision < state["revision"],"Choose an existing material revision")
        model = asset.load(session.snapshot(revision))
    def art(identifier):
        info=state["art"].get(identifier)
        require(info is not None,"Choose an attached art ID")
        raw=(session.folder/"art"/(info["sha256"]+".png")).read_bytes()
        require(hashlib.sha256(raw).hexdigest()==info["sha256"],"Attached art changed")
        return raw
    if key in ("build_metric_atlas","inspect_texel_density"):
        from .precision import dimensions, install, measure, propose
        p = args.get("precision")
        if key == "build_metric_atlas":
            return install(model, name_of(args["name"]), p)
        chart = args.get("chart")
        report = measure(model,model.records[chart]["value"],p) if chart else propose(model,p)[1]
        return {"dimensions":dimensions(model), **report}
    if key=="bake_sample_material":
        result=bake(model,name_of(args["name"]),args["bindings"],**{k:args[k] for k in ("base","chart","resolution","precision") if k in args})
        state.setdefault("propProduct","base")
        return result
    if key in ("import_material_sample","register_material_sample"):
        name=name_of(args["name"])
        previous=model.records.get(name,{}).get("value",{})
        require(not previous or isinstance(previous,dict) and previous.get("kind")==KIND,"This name belongs to another record")
        if key=="import_material_sample":
            inbox=(session.folder/"inbox").resolve()
            path=(inbox/args["file"]).resolve()
            require(path.is_relative_to(inbox) and path.suffix.lower()==".surfsample","Choose a .surfsample in the session inbox")
            value=load_package(path)
        else:
            options={k:args[k] for k in ("zones","params","evidence","description","max_size") if k in args}
            value=create(art(args["reference"]),args["quad"],args["size_mm"],args["preset"],
                         maps={k:art(v) for k,v in args.get("maps",{}).items()},**options)
        record(name,value)
        return {"sample":name,**summary(value)}
    name=name_of(args["sample"])
    sample=model.records.get(name,{}).get("value",{})
    require(isinstance(sample,dict) and sample.get("kind")==KIND,"Unknown material sample")
    if key=="tune_material_sample":
        value=tune(sample,args["params"],size_mm=args.get("size_mm"))
        record(name,value)
        return {"sample":name,**summary(value)}
    if key=="choose_material_trial":
        ref=args["review"]
        require(len(ref)==64 and all(c in "0123456789abcdef" for c in ref),"Invalid material review ID")
        import json
        report=json.loads((session.folder/"sample-reviews"/(ref+".json")).read_text("utf8"))
        require(hashlib.sha256(asset.canonical(report)).hexdigest()==ref,"Changed material trial receipt")
        value=selected(sample,report,args["roughness"])
        record(name,value)
        return {"sample":name,**summary(value)}
    if key=="export_material_sample":
        file=session.folder/"exports"/(name_of(args.get("name",name))+".surfsample")
        save_package(sample,file)
        return {"sample":name,"file":str(file),"digest":sample["digest"]}
    if key=="compare_material_capture":
        image,report=compare_capture(sample,art(args["candidate"]),args["quad"])
        report.update(renderer="attached capture",candidateArt=args["candidate"])
    elif key=="capture_unreal_material":
        from .unreal_review import unreal_review
        image,report,raw=unreal_review(sample,args.get("candidates"),camera=args.get("camera"),quad=args.get("quad",FULL),
                                       size=args.get("size",[768,512]),exposure_ev=args.get("exposure_ev"))
        if raw:
            report["candidateArt"]=session._add_art(state,raw,"Unreal camera "+args["camera"])["art"]
    else:
        image,report=review(sample,args.get("candidates"))
    result=session.preview(png(image),"sample-review",1024)
    result.update(report,sample=name,revision=revision)
    receipt=hashlib.sha256(asset.canonical(result)).hexdigest()
    folder=session.folder/"sample-reviews"
    folder.mkdir(exist_ok=True)
    from .agent import atomic_json
    atomic_json(folder/(receipt+".json"),result)
    result["review"]=receipt
    state["lastReferenceComparison"]=result
    return result

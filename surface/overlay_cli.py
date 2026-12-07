"""Generate, exchange, apply and inspect PBR bitmap layers with the same code as the desktop."""
import json
from pathlib import Path
from . import asset
from .model import require
from .overlay import FILES,bitmap_layer,folder_source,load_package,save_package
from .overlay_art import STYLES,generate
from .weathering import bake_stack


def bake_records(mesh,name,base,entries,additional=None,ao=None):
    from dataclasses import replace
    from .export import validate_prop_paint
    table={**mesh.records,**(additional or {})}
    require(isinstance(name,str) and name.strip() and name!=base,"选择干净底材及独立的成品名称")
    old=table.get(name,{}).get("value")
    require(old is None or isinstance(old,dict) and old.get("application")=="weathered","成品名已被其他记录使用")
    if not base:
        from .precision import propose,require_budget
        from .material import png
        from PIL import Image
        base=name+" · 中性底材"
        if base not in table:
            chart=name+" · 实物 UV";require(chart not in table,"自动图集名已被使用")
            at,r=propose(mesh);require_budget(r)
            table[chart]={"source":"physical decal substrate","value":at};size=at["resolution"]
            def rgb(color):return png(Image.new("RGB",(size,size),color))
            value=dict(kind="prop-paint/2",application="base",chart=chart,chartDigest=asset.chart_digest(at),
                       size=size,layers=[],part=None,course=None,bindings=asset.prop_binding_digest(mesh,None,[]),
                       baseColor="#adadad",roughness=.55,metallic=0.,style={},openSeam=True,
                       albedo=rgb((173,173,173)),normal=rgb((128,128,255)),metalRough=rgb((255,140,0)))
            table[base]={"source":"physical decal substrate","value":value}
        else:require(table[base]["source"]=="physical decal substrate","自动底材名已被使用")
    require(base in table,"找不到指定的干净底材")
    validate_prop_paint(replace(mesh,records=table),table[base]["value"])
    shared={k for n,r in table.items() if n!=name and isinstance(r["value"],dict)
            and r["value"].get("application")=="weathered" for k in r["value"]["stackLayers"]}
    names=[];remapped={}
    for key,v in entries:
        original=key
        require(original not in remapped,"图层名重复")
        v=dict(v)
        if v.get("maskFrom"):v["maskFrom"]=remapped.get(v["maskFrom"],v["maskFrom"])
        if v.get("removes"):v["removes"]={remapped.get(k,k):fraction for k,fraction in v["removes"].items()}
        previous=table.get(key,{}).get("value")
        require(isinstance(key,str) and key.strip() and key not in (name,base) and key not in names,"图层名重复或冲突")
        require(previous is None or isinstance(previous,dict) and previous.get("kind")=="material-layer/1","图层名已被其他记录使用")
        if key in shared and previous!=v:
            stem=f"{key} · {name}";key=stem;index=2
            while key in table and (key in shared or key not in (old or {}).get("stackLayers",[])):
                key=f"{stem} {index}";index+=1
        remapped[original]=key
        names.append(key);table[key]={"source":"bitmap layer workbench","value":v}
    cfg=ao or {}
    result=bake_stack(mesh,table,base,names,cfg.get("radiusMm",0.),cfg.get("spacingMm",12.),cfg.get("directions",16))
    table[name]={"source":"ordered PBR overlays","value":result}
    mesh.records=table
    return {"paint":name,"chart":result["chart"],"size":result["size"],"statistics":result["layerStats"]}


def commands(parent):
    sub=parent.add_parser("overlay",help="PBR bitmap decals and signed relief").add_subparsers(dest="overlay_cmd",required=True)
    g=sub.add_parser("generate");g.add_argument("kind",choices=tuple(STYLES));g.add_argument("output",type=Path)
    g.add_argument("--size-mm",nargs=2,type=float,default=(100,65));g.add_argument("--pixels",type=int,default=768)
    g.add_argument("--seed",type=int,default=7);g.add_argument("--text",default="林 97")
    g.add_argument("--depth-mm",type=float);g.add_argument("--color")
    pack=sub.add_parser("pack");pack.add_argument("folder",type=Path);pack.add_argument("output",type=Path)
    pack.add_argument("--width-mm",type=float);pack.add_argument("--height-range-mm",type=float,nargs=2)
    unpack=sub.add_parser("unpack");unpack.add_argument("package",type=Path);unpack.add_argument("folder",type=Path)
    for cmd in ("import","export"):
        p=sub.add_parser(cmd);p.add_argument("asset",type=Path)
        if cmd=="import":p.add_argument("package",type=Path)
        p.add_argument("output",type=Path);p.add_argument("--name",required=True)
    b=sub.add_parser("bake");b.add_argument("asset",type=Path);b.add_argument("recipe",type=Path);b.add_argument("output",type=Path)


def unpack_source(source,folder):
    import tempfile,os
    folder=Path(folder);folder.mkdir(exist_ok=True,parents=True)
    desc={k:v for k,v in source.items() if k!="maps"}
    entries={FILES[k]:v for k,v in source["maps"].items()}
    entries["overlay.json"]=asset.canonical(desc)
    for name,data in entries.items():
        target=folder/name
        require(not target.exists() or target.read_bytes()==data,"导出目录包含同名但不同的贴图，请选择空目录")
    for name,data in entries.items():
        target=folder/name
        if target.exists():continue
        fd,tmp=tempfile.mkstemp(dir=folder,suffix=".tmp")
        try:
            with os.fdopen(fd,"wb") as f:f.write(data)
            os.replace(tmp,target)
        finally:Path(tmp).unlink(missing_ok=True)
    return {"folder":str(folder),"maps":list(entries)}


def invoke(a):
    cmd=a.overlay_cmd
    if cmd=="generate":
        src=generate(a.kind,*a.size_mm,pixels=a.pixels,seed=a.seed,text=a.text,depth_mm=a.depth_mm,tint=a.color)
    elif cmd=="pack":src=folder_source(a.folder,a.width_mm,a.height_range_mm)
    elif cmd=="unpack":return unpack_source(load_package(a.package),a.folder)
    else:
        mesh=asset.load(a.asset)
        if cmd=="export":src=mesh.records[a.name]["value"]
        elif cmd=="import":
            require(a.name.strip() and a.name not in mesh.records,"使用新的素材名称")
            src=load_package(a.package);mesh.records[a.name]={"source":"portable PBR overlay","value":src}
            asset.save(mesh,a.output);return {"asset":str(a.output),"source":a.name}
        else:
            data=json.loads(a.recipe.read_text("utf-8-sig"))
            for n,file in data.get("sources",{}).items():
                src=load_package(a.recipe.parent/file)
                prior=mesh.records.get(n,{}).get("value")
                require(prior is None or isinstance(prior,dict) and prior.get("kind")=="texture-source/1"
                        and asset.canonical({k:v for k,v in prior.items() if k!="maps"})==asset.canonical({k:v for k,v in src.items() if k!="maps"}),
                        f"素材名 {n} 已被使用")
                mesh.records[n]={"source":"portable PBR overlay","value":src}
            rows=[]
            for spec in data["layers"]:
                if isinstance(spec,str):rows.append((spec,mesh.records[spec]["value"]));continue
                kwargs=dict(spec);n=kwargs.pop("name")
                if "heightGain" in kwargs:kwargs["height_gain"]=kwargs.pop("heightGain")
                rows.append((n,bitmap_layer(**kwargs)))
            result=bake_records(mesh,data["name"],data.get("base"),rows,ao=data.get("ao"))
            asset.save(mesh,a.output);return dict(result,asset=str(a.output))
    save_package(src,a.output)
    return {"file":str(a.output),"size":src["size"],"widthMm":src["widthMm"],"maps":list(src["maps"])}

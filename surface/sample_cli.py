"""File-oriented interface to the same swatches and recipes as the desktop editor."""

import json
from pathlib import Path

from . import asset
from .material_sample import FULL, KIND, create, load_package, save_package, summary
from .model import require


def commands(parent):
    sub=parent.add_parser("sample",help="register, reuse and review physical material samples").add_subparsers(dest="sample_command",required=True)
    reg=sub.add_parser("register")
    reg.add_argument("image",type=Path); reg.add_argument("recipe",type=Path); reg.add_argument("output",type=Path)
    bake=sub.add_parser("bake")
    bake.add_argument("asset",type=Path);bake.add_argument("recipe",type=Path);bake.add_argument("output",type=Path)
    inspect=sub.add_parser("inspect")
    inspect.add_argument("sample",type=Path)
    view=sub.add_parser("review")
    view.add_argument("sample",type=Path);view.add_argument("output",type=Path)
    view.add_argument("--unreal",action="store_true");view.add_argument("--camera")
    view.add_argument("--candidates",type=float,nargs="+");view.add_argument("--exposure",type=float)
    view.add_argument("--quad",type=Path,help="JSON file of normalized image corners")
    view.add_argument("--size",nargs=2,type=int,metavar=("WIDTH","HEIGHT"),default=[768,512])
    comp=sub.add_parser("compare")
    comp.add_argument("sample",type=Path);comp.add_argument("render",type=Path);comp.add_argument("output",type=Path)
    comp.add_argument("--quad",type=Path)
    settings=sub.add_parser("configure-unreal")
    settings.add_argument("executable",type=Path);settings.add_argument("--project",default="")


def read(path):
    return json.loads(path.read_text("utf-8-sig"))


def invoke(args):
    cmd=args.sample_command
    if cmd=="register":
        spec=read(args.recipe)
        spec["maps"]={role:(args.recipe.parent/path).read_bytes() for role,path in spec.get("maps",{}).items()}
        value=create(args.image.read_bytes(),**spec)
        save_package(value,args.output)
        return {"file":str(args.output),**summary(value)}
    if cmd=="bake":
        from .sample_bake import bake
        from .agent import name_of
        mesh=asset.load(args.asset);spec=read(args.recipe)
        for n,path in spec.pop("samples",{}).items():
            name_of(n)
            prior=mesh.records.get(n,{}).get("value")
            require(prior is None or isinstance(prior,dict) and prior.get("kind")==KIND,"Sample name collides with "+n)
            mesh.records[n]={"source":"portable material sample","value":load_package(args.recipe.parent/path)}
        spec["name"]=name_of(spec["name"])
        result=bake(mesh,**spec)
        asset.save(mesh,args.output)
        return {**result,"asset":str(args.output)}
    if cmd=="configure-unreal":
        from .unreal_review import configure
        configure(args.executable,args.project)
        return {"server":str(args.executable),"project":args.project}
    sample=load_package(args.sample)
    if cmd=="inspect":
        return summary(sample)
    from .sample_review import compare_capture, review
    quad=read(args.quad) if args.quad else FULL
    if cmd=="compare":
        image,report=compare_capture(sample,args.render.read_bytes(),quad)
    elif args.unreal:
        from .unreal_review import unreal_review
        image,report,raw=unreal_review(sample,args.candidates,camera=args.camera,quad=quad,size=args.size,exposure_ev=args.exposure)
        if raw:
            path=args.output.with_name(args.output.stem+"-capture.png")
            path.write_bytes(raw)
            report["captureFile"]=str(path)
    else:
        require(not args.camera and args.exposure is None and args.quad is None,"Scene camera settings require --unreal")
        image,report=review(sample,args.candidates)
    image.save(args.output)
    receipt=args.output.with_suffix(".json")
    require(receipt!=args.output,"Choose an image output extension")
    receipt.write_text(json.dumps(report,ensure_ascii=False,indent=2),"utf8")
    return {"image":str(args.output),"report":str(receipt)}

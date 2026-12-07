import argparse
import json
from pathlib import Path
import sys

import numpy as np

from . import __version__, asset
from .importers import read_fbx, read_obj, write_obj
from .model import require
from .topology import Patch


def main(argv=None):
    cli = argparse.ArgumentParser(prog="surf", description="Surface geometry format and query language")
    cli.add_argument("--version",action="version",version=f"Surface Studio {__version__}")
    cmd = cli.add_subparsers(dest="command", required=True)
    imp = cmd.add_parser("import", help="convert a static OBJ or FBX to surfasset")
    imp.add_argument("source", type=Path)
    imp.add_argument("output", type=Path)
    imp.add_argument("--unit", choices=("source", "mm", "cm", "m"), default=None,
                     help="label the units of an OBJ")
    build = cmd.add_parser("build", help="compile a .surf geometry program")
    build.add_argument("script", type=Path)
    build.add_argument("output", type=Path)
    check = cmd.add_parser("inspect", help="verify the asset and summarize its geometry")
    check.add_argument("asset", type=Path)
    run = cmd.add_parser("run", help="execute a .surf program against a surfasset")
    run.add_argument("asset", type=Path)
    run.add_argument("script", type=Path)
    run.add_argument("--save", type=Path, help="persist recorded queries and their results")
    unwrap=cmd.add_parser("unwrap",help="generate and pack UVs for the entire original model")
    unwrap.add_argument("asset",type=Path);unwrap.add_argument("output",type=Path)
    unwrap.add_argument("--resolution",type=int,default=2048);unwrap.add_argument("--gutter",type=int,default=6)
    unwrap.add_argument("--name",default="objectUV");unwrap.add_argument("--course");unwrap.add_argument("--boost",type=float,default=3.5)
    unwrap.add_argument("--target-size",type=int);unwrap.add_argument("--feature-mm",type=float);unwrap.add_argument("--min-texels",type=float,default=3.)
    unwrap.add_argument("--region",help="named region with a physical sampling budget")
    ex = cmd.add_parser("export-obj", help="export source polygons, corner attributes and lines")
    ex.add_argument("asset", type=Path)
    ex.add_argument("output", type=Path)
    game = cmd.add_parser("export", help="export a static OBJ or GLB, optionally bake a saved UV chart")
    game.add_argument("asset", type=Path)
    game.add_argument("output", type=Path)
    game.add_argument("--chart", help="chart record made with record name = chart(w)")
    game.add_argument("--paint", help="saved material layer to embed in GLB")
    game.add_argument("--only-chart", action="store_true", help="export just the charted patch")
    game.add_argument("--flat", action="store_true", help="export a single static mesh instead of semantic part nodes")
    audit = cmd.add_parser("export-check", help="check geometry, PBR maps and lighting data without writing a model")
    audit.add_argument("asset",type=Path)
    audit.add_argument("--format",choices=("glb","obj"),default="glb")
    audit.add_argument("--chart");audit.add_argument("--paint")
    audit.add_argument("--only-chart",action="store_true");audit.add_argument("--flat",action="store_true")
    audit.add_argument("--report",type=Path)
    verify = cmd.add_parser("verify-studio", help="exercise the installed native UI and GPU using the included samples")
    verify.add_argument("--screenshot",type=Path)
    source=cmd.add_parser("texture-source",help="embed aligned material PNGs or an image source in a project")
    source.add_argument("asset",type=Path);source.add_argument("output",type=Path);source.add_argument("--name",required=True)
    source.add_argument("--width-mm",type=float,required=True);source.add_argument("--description",default="Imported material")
    source.add_argument("--coverage-from",choices=("luminance","inverted","alpha"),default="luminance")
    from .texture_source import CHANNELS
    for channel in sorted(CHANNELS):source.add_argument("--"+channel,type=Path)
    bundle=cmd.add_parser("export-textures",help="export a layered PBR texture set with channel manifest and masks")
    bundle.add_argument("asset",type=Path);bundle.add_argument("output",type=Path);bundle.add_argument("--paint",required=True)
    replay=cmd.add_parser("replay-textures",help="rebuild a texture-set recipe over its clean asset from the embedded material sources")
    replay.add_argument("asset",type=Path);replay.add_argument("bundle",type=Path);replay.add_argument("output",type=Path)
    timber=cmd.add_parser("timber-bake",help="bake physically continuous wooden pieces over an existing prop material")
    timber.add_argument("asset",type=Path);timber.add_argument("recipe",type=Path);timber.add_argument("output",type=Path)
    timber.add_argument("--name",default="Solid_Timber")
    audit=cmd.add_parser("timber-audit",help="measure paired seams and generate a selectable heatmap report")
    audit.add_argument("asset",type=Path);audit.add_argument("--paint",required=True)
    audit.add_argument("--bindings-from");audit.add_argument("--report",type=Path)
    audit.add_argument("--heatmap",type=Path);audit.add_argument("--mip",type=int)
    print_bake=cmd.add_parser("print-bake",help="Lay out and bake registered plane and cylindrical prints")
    print_bake.add_argument("asset",type=Path);print_bake.add_argument("recipe",type=Path);print_bake.add_argument("output",type=Path)
    print_bake.add_argument("--name",default="Registered print")
    print_check=cmd.add_parser("print-audit",help="Read a saved print at physical positions and different mip sizes")
    print_check.add_argument("asset",type=Path);print_check.add_argument("--paint",required=True)
    print_check.add_argument("--levels",type=int,nargs="+");print_check.add_argument("--report",type=Path);print_check.add_argument("--previews",type=Path)
    print_check.add_argument("--glb",type=Path,help="Measure the exported GLB at its actual float32 geometry and UVs")
    from .agent_cli import commands
    commands(cmd)
    from . import sample_cli
    sample_cli.commands(cmd)
    from . import precision_cli
    precision_cli.commands(cmd)
    from . import overlay_cli
    overlay_cli.commands(cmd)
    args = cli.parse_args(argv)
    try:
        if args.command=="overlay":
            result=overlay_cli.invoke(args)
        elif args.command=="precision":
            result=precision_cli.invoke(args)
        elif args.command=="sample":
            result=sample_cli.invoke(args)
        elif args.command == "agent":
            from .agent_cli import invoke
            result=invoke(args)
            if result is None:return 0
        elif args.command == "verify-studio":
            from tests.studio_smoke import main as verify_studio
            result = verify_studio(args.screenshot)
        elif args.command == "import":
            ext = args.source.suffix.lower()
            require(ext in (".obj", ".fbx"), "Supported mesh inputs: OBJ, FBX")
            if ext == ".fbx":
                require(args.unit is None, "FBX units come from the scene")
                mesh = read_fbx(args.source)
            else:
                mesh = read_obj(args.source, args.unit or "source")
            asset.save(mesh, args.output)
            result = {"asset": str(args.output), "vertices": len(mesh.xyz), "triangles": len(mesh.triangles)}
        elif args.command in ("run", "build"):
            from .language import execute
            m = asset.load(args.asset) if args.command == "run" else None
            source = sys.stdin.read() if str(args.script) == "-" else args.script.read_text(encoding="utf-8-sig")
            m, result = execute(source, m)
            dst = args.output if args.command == "build" else args.save
            if dst:
                asset.save(m, dst)
        elif args.command=="unwrap":
            from .prop_uv import auto_atlas
            m=asset.load(args.asset)
            require(args.name not in m.records,"Use a new atlas name to preserve existing material bindings")
            require(args.course is None or args.course in m.records,"Unknown detail course")
            ref=m.records[args.course]["value"] if args.course else None
            require(args.region is None or args.region in m.records,"Unknown detail region")
            part=m.records[args.region]["value"] if args.region else None
            uv=auto_atlas(Patch(m),args.resolution,args.gutter,ref,args.boost if ref or part else 1.,
                          target_size=args.target_size,feature_mm=args.feature_mm,min_texels=args.min_texels,priority_region=part)
            args_text=json.dumps({"resolution":args.resolution,"gutter":args.gutter,"course":args.course,"region":args.region,
                                  "boost":args.boost if ref or part else 1.,"targetSize":args.target_size,"featureMm":args.feature_mm,"minTexels":args.min_texels})
            m.records[args.name]={"source":"unwrap "+args_text,"value":uv};asset.save(m,args.output)
            result={k:v for k,v in uv.items() if not isinstance(v,np.ndarray)}
            result.update(asset=str(args.output),faces=uv["sourceFaces"],cells=len(uv["faces"]),record=args.name)
        elif args.command=="print-bake":
            from .registered_print import bake
            m=asset.load(args.asset);result=bake(m,json.loads(args.recipe.read_text("utf-8-sig")),args.name);asset.save(m,args.output)
        elif args.command=="print-audit":
            from .print_proof import audit
            result=audit(asset.load(args.asset),args.paint,args.levels,args.previews,args.glb)
            if args.report:args.report.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
        elif args.command=="timber-bake":
            from .timber import bake
            m=asset.load(args.asset)
            result=bake(m,json.loads(args.recipe.read_text("utf-8-sig")),args.name)
            asset.save(m,args.output)
        elif args.command=="timber-audit":
            from .timber_seams import inspect,projection
            m=asset.load(args.asset)
            report=inspect(m,args.paint,args.bindings_from,[args.mip] if args.mip else None)
            if args.report:args.report.write_text(json.dumps(report,ensure_ascii=False),encoding="utf8")
            if args.heatmap:projection(m,report,-1)[0].save(args.heatmap)
            result=report["summary"]
        elif args.command=="texture-source":
            from .texture_source import build_source,import_image,source_summary
            m=asset.load(args.asset);maps={k:import_image(getattr(args,k)) for k in CHANNELS if getattr(args,k) is not None}
            value=build_source(maps,args.width_mm,{"origin":"local import","description":args.description},args.coverage_from)
            old=m.records.get(args.name,{}).get("value",{})
            require(not old or old.get("kind")=="texture-source/1","Name belongs to another record")
            m.records[args.name]={"source":"local texture import","value":value};asset.save(m,args.output)
            result={"asset":str(args.output),"source":args.name,**source_summary(value)}
        elif args.command=="export-textures":
            from .texture_set import export_set
            result=export_set(asset.load(args.asset),args.paint,args.output)
        elif args.command=="replay-textures":
            from .texture_set import replay_set
            m=asset.load(args.asset);result=replay_set(m,args.bundle);asset.save(m,args.output)
            result["asset"]=str(args.output)
        elif args.command == "inspect":
            m = asset.load(args.asset)
            result = dict(format=f"surfasset/{m.format_version}", vertices=len(m.xyz), edges=len(m.data["edges"]),
                          polygons=len(m.data["polygon_groups"]), triangles=len(m.triangles),
                          overview=Patch(m).summary(), meta=m.meta, records=list(m.records))
        elif args.command == "export":
            from .export import export_model
            result = export_model(asset.load(args.asset),args.output,args.chart,args.only_chart,paint_name=args.paint,flat=args.flat)
        elif args.command == "export-check":
            from .export import inspect_export
            result = inspect_export(asset.load(args.asset),args.format,args.chart,args.only_chart,
                                    paint_name=args.paint,flat=args.flat)
            if args.report:
                args.report.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
        else:
            m = asset.load(args.asset)
            e = np.sort(m.data["edges"], axis=1)
            require(m.meta.get("source") in ("OBJ", "FBX") or len(np.unique(e, axis=0)) == len(e),
                    "OBJ cannot distinguish parallel edge identities with identical endpoints")
            write_obj(m, args.output)
            result = {"obj": str(args.output)}
        print(json.dumps(result, ensure_ascii=sys.stdout.encoding.lower() != "utf-8", allow_nan=False))
        if args.command=="export-check" and not result["passed"]:return 1
        if args.command=="precision" and result.get("passed") is False:return 1
        if args.command=="agent" and args.agent_command=="call" and not result.get("ok",True):return 1
        return 0
    except (ValueError, OSError, RuntimeError, ImportError, KeyError) as e:
        print(f"surf: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

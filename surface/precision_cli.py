"""File interface for metric calibration, packing and auditing existing UVs."""

import json
from pathlib import Path

from . import asset
from .model import require
from .precision import calibrated, dimensions, measure, propose, require_budget


def commands(parent):
    sub = parent.add_parser("precision", help="physical size and tiered PBR texel density").add_subparsers(
        dest="precision_command", required=True)
    info = sub.add_parser("size")
    info.add_argument("asset", type=Path)
    cal = sub.add_parser("calibrate")
    cal.add_argument("asset", type=Path)
    cal.add_argument("output", type=Path)
    mode = cal.add_mutually_exclusive_group(required=True)
    mode.add_argument("--unit", choices=("mm","cm","m"))
    mode.add_argument("--axis", choices=("x","y","z"))
    mode.add_argument("--vertices", type=int, nargs=2)
    cal.add_argument("--length-mm", type=float)
    for cmd in ("plan","layout","audit"):
        entry = sub.add_parser(cmd)
        entry.add_argument("asset", type=Path)
        entry.add_argument("--policy", type=Path, help="JSON tier targets and part assignments")
        if cmd == "layout":
            entry.add_argument("output", type=Path)
            entry.add_argument("--name", default="Metric UV")
        if cmd == "audit":
            entry.add_argument("--chart", help="omit to measure the imported corner UVs")
            entry.add_argument("--size", nargs="+", type=int, help="actual texture width [height]")


def invoke(args):
    mesh = asset.load(args.asset)
    cmd = args.precision_command
    if cmd == "size":
        return dimensions(mesh)
    if cmd == "calibrate":
        require(args.asset.resolve() != args.output.resolve(), "请将校准副本保存到另一个文件")
        new = calibrated(mesh, unit=args.unit, axis=args.axis, vertices=args.vertices, length_mm=args.length_mm)
        asset.save(new, args.output)
        return dict(dimensions(new), file=str(args.output), retainedRecords=list(new.records))
    p = json.loads(args.policy.read_text("utf-8-sig")) if args.policy else None
    if cmd == "audit":
        size = args.size
        if size and len(size) == 1:
            size = size[0]
        chart = mesh.records[args.chart]["value"] if args.chart else None
        return measure(mesh, chart, p, size)
    chart, report = propose(mesh, p)
    if cmd == "layout":
        require_budget(report)
        require(args.name.strip() and args.name not in mesh.records, "请使用新的图集名称")
        mesh.records[args.name] = {"source":"physical texel density", "value":chart}
        asset.save(mesh, args.output)
        report["asset"] = str(args.output)
    return report

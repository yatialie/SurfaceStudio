"""Repeat the cloth-only A/B on the actual Agent delivery and publish its editable example."""
import argparse
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFont

from surface import asset
from surface.agent import Session
from surface.export import export_model
from surface.texture_set import replay_program
from surface.weathering import bake_stack
from tests.intrinsic_acceptance import decode_glb, geometry_checks
from tests.prop_holdout import ROOT, dump, sha
from tests.weather_acceptance import decode


def comparison(folder, previous):
    cells = [
        ("生成参考 · 干边与薄膜的美术目标", previous.parent / "reference-comparison/reference-tray.png"),
        ("0.6 · 原单层杯印", previous / "blender/used-tray.png"),
        ("0.7 · 三层沉积，擦拭关闭", folder / "blender/clean-tray.png"),
        ("0.7 · 同一份材质，擦拭开启", folder / "blender/used-tray.png"),
    ]
    width, height, label = 700, 435, 44
    board = Image.new("RGB", (width*2+9, (height+label)*2+9), "#e9ece9")
    draw = ImageDraw.Draw(board)
    font = ImageFont.truetype("msyh.ttc", 23)
    for i, (name, file) in enumerate(cells):
        x, y = (i%2)*(width+9), (i//2)*(height+label+9)
        draw.text((x+12, y+6), name, font=font, fill="#253837")
        with Image.open(file) as im:
            board.paste(ImageOps.fit(im.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS), (x, y+label))
    board.save(folder / "tray-comparison.jpg", quality=94, subsampling=0)


def audit(folder, previous):
    session = Session(folder / "session")
    state = session.read()
    assert state["status"] == "completed"
    mesh = session.load_mesh(state)
    delivery = state["outcome"]["delivery"]
    paint = delivery["paint"]
    final = mesh.records[paint]["value"]
    glb = session.folder / "exports" / delivery["file"]
    assert sha(glb) == delivery["sha256"]
    names = final["stackLayers"]
    strokes = {k: mesh.records[k]["value"] for k in names if mesh.records[k]["value"]["effect"] == "wipe"}
    assert len(strokes) == 1
    stroke, spec = next(iter(strokes.items()))
    # Keep the editable source templates and every original surface region.
    mesh.records = {k: r for k, r in mesh.records.items() if k in (paint, final["basePaint"]) or not asset.is_paint(r["value"])}
    asset.save(mesh, ROOT / "examples/Espresso-Wiped-070.surfasset")
    (ROOT / "examples/Espresso-070.surf").write_text(replay_program(mesh, paint), encoding="utf-8")
    table = dict(mesh.records)
    table[stroke] = {"source": "disabled for matched control", "value": {**spec, "enabled": False}}
    ao = final["aoSettings"]
    before = bake_stack(mesh, table, final["basePaint"], names, ao["radiusMm"], ao["spacingMm"], ao["directions"])
    table[paint] = {"source": "control", "value": before}
    mesh.records = table
    control = folder / "Before-Wipe.glb"
    export_model(mesh, control, paint_name=paint)
    info = json.loads((previous / "inspection.json").read_text(encoding="utf-8"))
    info.update(glb=str(glb.resolve()), baseGlb=str(control.resolve()))
    dump(folder / "inspection.json", info)
    for name in ("ao-probes.npy", "detail-points.npz"):
        copyfile(previous / name, folder / name)
    for name in ("CREDIT.txt", "LICENSE.TXT"):
        copyfile(previous / name, folder / name)
        copyfile(previous / name, glb.parent / name)
    tri, uv, parents, owners, nodes, images = decode_glb(glb)
    geometry = geometry_checks(tri, uv, parents, mesh.xyz[mesh.triangles], table[final["chart"]]["value"])
    for path in (control, Path(json.loads((previous / "inspection.json").read_text(encoding="utf-8"))["glb"])):
        other = decode_glb(path)
        assert all(np.array_equal(x, y) for x, y in zip((tri, uv, parents, owners), other[:4]))
        assert nodes.keys() == other[4].keys() and all(nodes[k]["parent"] == other[4][k]["parent"] for k in nodes)
    assert all(raw == final[key] for key, raw in images.items())
    contact = decode(final["layerMasks"][stroke], "L")
    assert set(before["layerMasks"]) == set(final["layerMasks"]) - {stroke}
    layers = {}
    for name, raw in before["layerMasks"].items():
        a = decode(raw, "L")
        b = decode(final["layerMasks"][name], "L")
        fraction = spec["removes"].get(name, 0)
        if fraction:
            max_error = 0.
            for y in range(0, len(a), 128):
                s = slice(y, y + 128)
                expected = a[s] * (1 - contact[s] * (fraction / 255))
                max_error = max(max_error, float(np.abs(b[s] - expected).max()))
            assert max_error < 1.6 and np.any(a != b), (name, max_error)
            removed = final["layerStats"][name]["removedAreaMm2"]
            layers[name] = {"removedEquivalentMm2": removed, "fractionOfOriginal": removed / before["layerStats"][name]["areaMm2"],
                            "maxMaskErrorBytes": max_error}
        else:
            assert np.array_equal(a, b), name
    def difference(key):
        a, b = (decode(p[key], "RGB") for p in (before, final))
        changed = a != b
        return [int(np.count_nonzero(changed[:, :, i])) for i in range(3)]
    mr = difference("metalRough")
    channels = {"baseColor": difference("albedo"), "occlusionRoughnessMetallic": mr, "normal": difference("normal")}
    assert mr[0] == 0 and min(mr[1:]) > 0 and min(channels["baseColor"]) > 0 and max(channels["normal"]) > 0
    assert final["relief"] != before["relief"] and final["mask"] == before["mask"]
    stats = dict(geometry=geometry, nodes=len(nodes), toolCalls=len(state["events"]), stack=names, stroke=stroke,
                 fractions=spec["removes"], widthMm=spec["lineWidthMm"], layers=layers, identicalOtherMasks=len(before["layerMasks"])-len(layers),
                 changedAtlasChannelTexels=channels, printMaskIdentical=True, glbSHA256=delivery["sha256"])
    dump(folder / "qa.json", stats)
    print(json.dumps(stats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=ROOT / "validation/surface-cleaning-070")
    parser.add_argument("--previous", type=Path, default=ROOT / "validation/material-studio-060/release")
    parser.add_argument("--comparison", action="store_true", help="Build the labeled plate after both Blender renders exist")
    args = parser.parse_args()
    if args.comparison:
        comparison(args.folder, args.previous)
    else:
        audit(args.folder, args.previous)

"""Portable registered-print input bundles and standalone PBR channels."""

import copy
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED
from PIL import Image, ImageOps
import numpy as np

from . import asset
from .export import validate_prop_paint
from .material import png
from .model import require


def save_set(mesh, name, path):
    p = mesh.records[name]["value"]
    validate_prop_paint(mesh, p)
    files = {
        "BaseColor.png": p["albedo"],
        "NormalGL.png": p["normal"],
        "ORM.png": p["metalRough"],
        "LetterMask.png": p["mask"],
    }
    orm = Image.open(BytesIO(p["metalRough"]))
    normal = Image.open(BytesIO(p["normal"])).convert("RGB")
    r, g, b = normal.split()
    files["NormalDX.png"] = png(Image.merge("RGB", (r, ImageOps.invert(g), b)))
    for k, channel in zip(("AmbientOcclusion", "Roughness", "Metallic"), orm.split()):
        files[k + ".png"] = png(channel)
    config = p["printRecipe"]
    sources = set(p["printMasters"]) | {s["artSource"] for s in config["prints"] if s.get("artSource")}
    sub = copy.copy(mesh)
    sub.records = {
        k: v
        for k, v in mesh.records.items()
        if k in sources or (isinstance(v["value"], dict) and v["value"].get("kind") == "surface-region/1")
    }
    with tempfile.TemporaryDirectory() as tmp:
        minimal = Path(tmp) / "inputs.surfasset"
        asset.save(sub, minimal)
        files["inputs.surfasset"] = minimal.read_bytes()
    manifest = {
        "format": "surface-registered-prints/1",
        "paint": name,
        "recipe": config,
        "masters": p["printMasters"],
        "geometry": asset.geometry_id(mesh.meta, asset.descriptors(mesh)),
        "inputSHA256": p["printDigest"],
        "chartSHA256": p["chartDigest"],
        "normalBasis": "MikkTSpace",
        "ORM": {"R": "occlusion", "G": "roughness", "B": "metallic"},
        "hashes": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
    }
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".zip.tmp")
    os.close(fd)
    try:
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=1) as z:
            for k, v in files.items():
                z.writestr(k, v)
            z.writestr("material.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return {
        "file": str(path),
        "maps": 8,
        "frames": len(p["printMasters"]),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def replay(mesh, z, info):
    from .registered_print import bake

    require(
        asset.geometry_id(mesh.meta, asset.descriptors(mesh)) == info["geometry"],
        "Print inputs belong to different geometry",
    )
    raw = z.read("inputs.surfasset")
    require(hashlib.sha256(raw).hexdigest() == info["hashes"]["inputs.surfasset"], "Corrupt print inputs")
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "inputs.surfasset"
        p.write_bytes(raw)
        inputs = asset.load(p)
    require(
        asset.geometry_id(inputs.meta, asset.descriptors(inputs)) == info["geometry"],
        "Embedded print geometry mismatch",
    )
    stage = copy.copy(mesh)
    stage.records = mesh.records.copy()

    def signature(v):
        if v["kind"] == "texture-source/1":
            return asset.canonical([v["mapHashes"], v["widthMm"], v["provenance"]])
        return (
            asset.canonical({k: x for k, x in v.items() if k != "faces"})
            + np.asarray(v["faces"], dtype="<u4").tobytes()
        )

    for k, r in inputs.records.items():
        v = r["value"]
        require(
            v.get("kind") in ("surface-region/1", "texture-source/1"), "Unexpected bundled print input"
        )
        if k in stage.records:
            old = stage.records[k]["value"]
            require(
                isinstance(old, dict) and old.get("kind") == v["kind"] and signature(old) == signature(v),
                "Print replay input collides with " + k,
            )
        stage.records[k] = r
    name = info["paint"]
    bake(stage, info["recipe"], name, replay_masters=set(info["masters"]))
    printed = stage.records[name]["value"]
    require(
        printed["printDigest"] == info["inputSHA256"] and printed["chartDigest"] == info["chartSHA256"],
        "Replayed print configuration differs",
    )
    for k, f in (
        ("albedo", "BaseColor.png"),
        ("normal", "NormalGL.png"),
        ("metalRough", "ORM.png"),
        ("mask", "LetterMask.png"),
    ):
        require(
            hashlib.sha256(printed[k]).hexdigest() == info["hashes"][f],
            "Replayed print map differs: " + f,
        )
    mesh.records = stage.records
    return {
        "paint": name,
        "matched": True,
        "frames": len(printed["printFrames"]),
        "inputSHA256": printed["printDigest"],
    }

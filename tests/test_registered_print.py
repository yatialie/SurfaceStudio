import copy
import json
from pathlib import Path
import tempfile
import struct
import unittest
from unittest.mock import patch
import numpy as np
from surface import asset
from surface.agent import Session
from surface.export import export_model
from surface.language import execute
from surface.model import SurfaceError, triangle_mesh
from surface.print_layout import make_frame, coordinates
from surface.print_proof import audit
from surface.registered_print import bake
from surface.texture_set import export_set, replay_set


def plate():
    points = [
        [-40, -25, 0],
        [40, -25, 0],
        [40, 25, 0],
        [-40, 25, 0],
        [8, -5, -2],
        [12, -5, -2],
        [12, 3, -2],
    ]
    m = triangle_mesh(points, [[0, 1, 2], [0, 2, 3], [4, 5, 6]], unit="mm")
    for name, ids in (("Panel", [0, 1]), ("Button", [2])):
        m.records[name] = {
            "source": "measured face set",
            "value": {
                "kind": "surface-region/1",
                "faces": np.array(ids, dtype="<u4"),
                "ids": [],
                "basis": "original-faces",
            },
        }
    return m


def cylinder():
    n = 24
    phi = np.arange(n) * 2 * np.pi / n
    points = np.vstack(
        [np.column_stack((18 * np.sin(phi), np.full(n, y), 18 * np.cos(phi))) for y in (0, 40)]
    )
    tris = []
    for i in range(n):
        j = (i + 1) % n
        tris.extend([[i, j, n + j], [i, n + j, n + i]])
    return triangle_mesh(points, tris, unit="mm")


def job(mode="plane"):
    line = {"text": "R2 →", "sizeMm": 4.2, "xMm": 2, "topMm": 3, "font": "bold", "color": "#FFFFFF"}
    if mode == "plane":
        frame = dict(
            name="Mark",
            mode="plane",
            part="Panel",
            sizeMm=[28, 12],
            outward=[0, 0, 1],
            up=[0, 1, 0],
            text=[line],
            fill="#183849",
        )
    else:
        frame = dict(
            name="Mark",
            mode="cylinder",
            part="*",
            originMm=[0, 0, 0],
            bottomMm=8,
            heightMm=24,
            radiusMm=18,
            front=[0, 0, 1],
            up=[0, 1, 0],
            fill="#183849",
            text=[dict(line, xMm=0, align="center")],
            protectMm=[[108, 6]],
        )
    return dict(
        resolution=256,
        targetSize=128,
        masterPixelsPerMm=4,
        featureMm=2,
        minTexels=1,
        gutter=4,
        minTextIoU=0.5,
        prints=[frame],
    )


class RegisteredPrintTests(unittest.TestCase):
    def test_metric_guides_offsets_and_coverage(self):
        m = plate()
        s = job()["prints"][0]
        e = next(i for i, pair in enumerate(m.data["edges"]) if set(pair) == {2, 3})
        s["registration"] = {
            "x": {"ref": "region", "name": "Button", "at": "center", "offsetMm": 1},
            "y": {"ref": "edge", "id": e, "at": "top", "offsetMm": -5},
        }
        f = make_frame(m, s)
        np.testing.assert_allclose(f["center"], [11, 14, 0])
        s["registration"]["x"] = {"ref": "point", "face": 0, "weights": [0.5, 0.5, 0], "offsetMm": 0}
        self.assertAlmostEqual(make_frame(m, s)["center"][0], 0)
        s["registration"]["y"]["offsetMm"] = 30
        with self.assertRaises(SurfaceError):
            make_frame(m, s)

    def test_periodic_coordinates_and_protected_meridian(self):
        m = cylinder()
        recipe = job("cylinder")
        bake(m, recipe, "Marked")
        p = m.records["Marked"]["value"]
        f = p["printFrames"][0]
        self.assertNotEqual(f["seamU"], 0)
        self.assertEqual(f["seamProtectedHits"], 0)
        np.testing.assert_allclose(
            coordinates(np.array([[0, 20, 18], [18, 20, 0], [0, 20, -18]]), f, 1)[:, 0],
            [0.5, 0.75, 0],
            atol=1e-12,
        )
        a = audit(m, "Marked", [256, 128])
        self.assertEqual(a["frames"][0]["coverage"], 1.0)
        self.assertGreater(a["frames"][0]["levels"][0]["textIoU"], 0.60)
        forced = copy.deepcopy(recipe)
        forced["prints"][0]["seamDegrees"] = 0
        bake(m, forced, "Forced")
        self.assertFalse(audit(m, "Forced", [128])["passed"])

    def test_cut_near_original_vertex_survives_float32_export(self):
        m = cylinder()
        angle = 1e-7
        rotation = np.array(
            [[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]]
        )
        m = triangle_mesh(m.xyz @ rotation.T, m.triangles, unit="mm")
        cfg = job("cylinder")
        cfg["prints"][0]["seamDegrees"] = 90
        bake(m, cfg, "Near seam")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bottle.glb"
            export_model(m, path, paint_name="Near seam", flat=True)
            result = audit(m, "Near seam", [128], glb=path)
            self.assertEqual(result["frames"][0]["coverage"], 1.0)

    def test_replay_flat_and_hierarchical_and_stale_guides(self):
        m = plate()
        cfg = job()
        cfg["prints"][0]["registration"] = {"x": {"ref": "region", "name": "Button"}}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            bake(m, cfg, "Mark")
            asset.save(m, folder / "result.surfasset")
            m = asset.load(folder / "result.surfasset")
            for flat in (True, False):
                export_model(m, folder / "a.glb", paint_name="Mark", flat=flat)
                proof = audit(m, "Mark", [128], glb=folder / "a.glb")
                self.assertEqual(proof["source"], "exported-glb")
                self.assertGreater(proof["frames"][0]["coverage"], 0.999)
            export_set(m, "Mark", folder / "recipe.zip")
            raw = (folder / "a.glb").read_bytes()
            length = struct.unpack_from("<I", raw, 12)[0]
            doc = json.loads(raw[20 : 20 + length])
            doc["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"] = 2
            header = json.dumps(doc, separators=(",", ":")).encode()
            header += b" " * (-len(header) % 4)
            binary = raw[20 + length :]
            wrong = folder / "wrong-slot.glb"
            wrong.write_bytes(
                struct.pack(
                    "<4sIIII", b"glTF", 2, 20 + len(header) + len(binary), len(header), 0x4E4F534A
                )
                + header
                + binary
            )
            with self.assertRaisesRegex(SurfaceError, "different print maps"):
                audit(m, "Mark", [128], glb=wrong)
            other = plate()
            with patch(
                "surface.print_layout.ImageFont.truetype",
                side_effect=AssertionError("unexpected font reload"),
            ):
                self.assertTrue(replay_set(other, folder / "recipe.zip")["matched"])
            export_model(other, folder / "b.glb", paint_name="Mark")
            self.assertEqual((folder / "a.glb").read_bytes(), (folder / "b.glb").read_bytes())
            m.records["Button"]["value"]["faces"] = np.array([1, 2], dtype="<u4")
            with self.assertRaisesRegex(SurfaceError, "inputs changed"):
                export_model(m, folder / "stale.glb", paint_name="Mark")

    def test_language_transaction_and_agent_receipt(self):
        m = plate()
        original = m.records
        cfg = job()
        script = (
            'surface 5\nemit print_project("Printed",'
            + json.dumps(cfg, ensure_ascii=False)
            + ",model)\nassert false"
        )
        with self.assertRaises(SurfaceError):
            execute(script, m)
        self.assertIs(m.records, original)
        with tempfile.TemporaryDirectory() as tmp:
            s = Session.create(m, Path(tmp) / "session", "Prepare a precisely registered label")

            def call(name, args):
                e = s.call(name, args, "regression")
                self.assertTrue(e["ok"], e["result"])
                return e["result"]

            call("bake_registered_print", {"name": "Printed", "recipe": cfg})
            self.assertIn("frames", call("inspect_print_mips", {"paint": "Printed", "levels": [128]}))
            call("verify_prop", {"paint": "Printed"})
            call("export_glb", {"name": "Label", "paint": "Printed"})
            self.assertEqual(
                call("finish", {"status": "completed", "message": "Done"})["status"], "completed"
            )

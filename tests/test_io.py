import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from surface import asset
from surface.importers import read_fbx, read_obj, write_obj
from surface.language import execute
from surface.model import SurfaceError, triangle_mesh
from surface.topology import Patch
from tests.controls import sleeves

ROOT = Path(__file__).resolve().parents[1]


class AssetIO(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_roundtrip_preserves_every_column_bitwise(self):
        m = sleeves()
        path = self.dir/"mesh.surfasset"
        asset.save(m, path)
        restored = asset.load(path)
        for name, initial in m.data.items():
            self.assertEqual(initial.tobytes(), restored.data[name].tobytes(), name)
        self.assertEqual(m.meta, restored.meta)

    def test_corruption_and_unknown_version(self):
        path = self.dir/"valid.surfasset"
        asset.save(sleeves(), path)
        with ZipFile(path) as z:
            entries = {name: z.read(name) for name in z.namelist()}
        changed = dict(entries)
        raw = bytearray(changed["geometry/positions.bin"])
        raw[0] ^= 1
        changed["geometry/positions.bin"] = bytes(raw)
        for i, bad in enumerate([changed, {**entries, "manifest.json": json.dumps(
                {**json.loads(entries["manifest.json"]), "version": 10})}]):
            dst = self.dir/f"{i}.surfasset"
            with ZipFile(dst, "w") as archive:
                for k, val in bad.items():
                    archive.writestr(k, val)
            with self.assertRaises(SurfaceError):
                asset.load(dst)

    def test_obj_negative_indices_and_uv_seam(self):
        p = self.dir/"seam.obj"
        p.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n"
                     "vt 0 0\nvt 1 1\nvn 0 0 1\ng fold\n"
                     "f -4/1/1 -3//1 -2//1\nf -3/2/1 -4/2/1 -1/2/1\n")
        m = read_obj(p, "cm")
        self.assertEqual(Patch(m).across(0, 0)["faces"], [1])
        self.assertEqual(m.data["corner_uv"].tolist(), [0,-1,-1,1,1,1])
        out = self.dir/"roundtrip.obj"
        write_obj(m, out)
        n = read_obj(out, "cm")
        for k in m.data:
            np.testing.assert_array_equal(m.data[k], n.data[k])

    def test_concave_polygon_winding_and_private_diagonal(self):
        p = self.dir/"concave.obj"
        p.write_text("v 0 0 0\nv 0 3 0\nv 1 1 0\nv 3 3 0\nv 3 0 0\nf 1 2 3 4 5\n")
        m = read_obj(p)
        self.assertEqual(m.data["corners"].tolist(), [0,1,2,3,4])
        xyz = m.xyz[m.triangles]
        areas = np.cross(xyz[:,1]-xyz[:,0], xyz[:,2]-xyz[:,0])[:,2]/2
        self.assertTrue(np.all(areas < 0))
        self.assertAlmostEqual(areas.sum(), -6.0)
        p.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\nf 1 2 3 4\n")
        m = read_obj(p)
        self.assertEqual(len(m.data["edges"]), 6)  # 4 boundary edges and 2 independent diagonals

    def test_points_lines_and_empty_patch(self):
        p = self.dir/"wire.obj"
        p.write_text("v 0 0 0\nv 1 1 1\nv 2 2 2\nl 1 2\np 3\n")
        m = read_obj(p)
        self.assertEqual((len(m.xyz), len(m.data["edges"]), len(m.triangles)), (3,1,0))
        self.assertFalse(Patch(m).report["annulus"])
        path = self.dir/"wire.surfasset"
        asset.save(m, path)
        self.assertEqual(asset.load(path).data["edges"].tolist(), [[0,1]])

    def test_source_compilation_signed_edges_and_records(self):
        m, _ = execute((ROOT/"examples/fold.surf").read_text(encoding="utf-8"))
        path = self.dir/"fold.surfasset"
        asset.save(m, path)
        n = asset.load(path)
        _, out = execute('surface 1\nemit saved("foldPoint").xyz\nemit across(model,F0,0).faces', n)
        self.assertEqual(out, [[3,0,0], [1]])
        self.assertEqual(m.data["uses"].tolist(), [[1,2,3],[-1,4,5]])

    def test_failed_run_never_commits_partial_records(self):
        m = sleeves()
        with self.assertRaisesRegex(SurfaceError, "Line 3"):
            execute("surface 1\nrecord partial = 123\nassert false", m)
        self.assertEqual(m.records, {})

    def test_interpreter_errors_have_lines(self):
        m = sleeves()
        for line in ["emit face_info(model, -1)", "emit component(model, true)", "let x = missing",
                     "emit topology([3])", "emit curve(section(model,[1,0,0],50),0)",
                     "emit unknown(3)", "emit overview(model).missing", "assert 3",
                     "emit [0][17]", "emit __import__('os')"]:
            with self.subTest(line=line), self.assertRaisesRegex(SurfaceError, "Line 2"):
                execute("surface 1\n"+line, m)

    def test_obj_invalid_index_is_diagnostic(self):
        p = self.dir/"bad.obj"
        p.write_text("v 0 0 0\nf 1 0 8\n")
        with self.assertRaisesRegex(SurfaceError, "bad.obj:2"):
            read_obj(p)

    def test_command_line_workflow_and_atomic_failure(self):
        path = self.dir/"mesh.surfasset"
        def cmd(*args):
            return subprocess.run([sys.executable,"-m","surface",*map(str,args)], cwd=ROOT,
                                  capture_output=True, text=True)
        a = cmd("import", ROOT/"examples/sleeves.obj", path, "--unit", "mm")
        self.assertEqual(a.returncode, 0, a.stderr)
        a = cmd("run", path, ROOT/"examples/sleeves.surf", "--save", path)
        self.assertEqual(a.returncode, 0, a.stderr)
        m = asset.load(path)
        self.assertGreater(len(m.records["dragon"]["value"]["anchors"]), 3)
        before = path.read_bytes()
        q = self.dir/"oops.surf"
        q.write_text("surface 1\nrecord broken = 3\nassert false\n")
        a = cmd("run", path, q, "--save", path)
        self.assertNotEqual(a.returncode, 0)
        self.assertEqual(before, path.read_bytes())

    def test_fbx_nodes_world_transform_units_and_control_points(self):
        # Minimal ASCII FBX with two instances of one seam-split quad pair.
        p = self.dir/"instances.fbx"
        p.write_text('''; FBX 7.4.0 project file
FBXHeaderExtension: { FBXHeaderVersion: 1003
  FBXVersion: 7400
}
GlobalSettings: { Properties70: {
 P: "UnitScaleFactor", "double", "Number", "", 1
} }
Objects: {
 Geometry: 100, "Geometry::fold", "Mesh" {
  Vertices: *18 { a: 0,0,0,1,0,0,0,1,0,1,0,0,0,0,0,0,0,1 }
  PolygonVertexIndex: *6 { a: 0,1,-3,3,4,-6 }
 }
 Model: 101, "Model::one", "Mesh" { Version: 232 }
 Model: 102, "Model::two", "Mesh" {
  Version: 232
  Properties70: { P: "Lcl Translation", "Lcl Translation", "", "A", 5,0,0 }
 }
}
Connections: {
 C: "OO",100,101
 C: "OO",100,102
 C: "OO",101,0
 C: "OO",102,0
}
''', encoding="ascii")
        m = read_fbx(p)
        self.assertEqual(len(m.xyz), 12)
        self.assertEqual(Patch(m).parts[0], 4)
        self.assertEqual(m.meta["unit"], "mm")
        self.assertAlmostEqual(float(np.ptp(m.xyz[:,0])), 60)

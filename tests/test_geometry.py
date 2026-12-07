import math
import unittest

import numpy as np

from surface.language import execute
from surface.model import SurfaceError, triangle_mesh
from surface.queries import scan
from surface.sections import nesting, section
from surface.topology import Patch
from surface.wrap import auto_spiral, spiral
from tests.controls import sleeves


class SleeveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = sleeves()
        cls.whole = Patch(cls.mesh)
        cls.outer, cls.cut, cls.inner = [cls.whole.component(i) for i in range(3)]

    def test_three_components_keep_same_geometry_separate(self):
        self.assertEqual(self.whole.parts[0], 3)
        for patch, chi, rims, annulus in [(self.outer, 0, 2, True), (self.cut, 1, 1, False),
                                         (self.inner, 0, 2, True)]:
            info = patch.report
            self.assertEqual((info["chi"], info["boundaryLoops"], info["annulus"]), (chi, rims, annulus))
            self.assertTrue(info["manifold"] and info["orientable"])
        np.testing.assert_allclose(self.mesh.xyz[self.outer.tri], self.mesh.xyz[self.cut.tri], atol=1e-13)

    def test_open_curve_names_both_coincident_boundary_edges(self):
        sectioned = section(self.cut, [0, 0, 1], 35)
        self.assertEqual(len(sectioned.curves), 1)
        curve = sectioned.curves[0]
        self.assertFalse(curve.closed)
        p, q = curve.endpoints
        self.assertNotEqual(p["id"], q["id"])
        self.assertEqual(p["boundaryEdges"], [p["id"]])
        self.assertEqual(q["boundaryEdges"], [q["id"]])
        np.testing.assert_allclose(p["point"]["xyz"], q["point"]["xyz"], atol=1e-12)

    def test_closed_paths_never_leak_to_other_layer(self):
        for z in (30, 35):  # the first plane contains a complete mesh ring
            cut = section(self.whole, [0, 0, 1], z)
            self.assertFalse(cut.branches or cut.coplanar)
            self.assertCountEqual([c.closed for c in cut.curves], [True, False, True])
            for c in cut.curves:
                face_ids = [pair[0]["face"] for pair in c.segments]
                self.assertEqual(len(set(self.whole.parts[1][face_ids])), 1)

    def test_spiral_is_one_physical_revolution_in_both_directions(self):
        windings = []
        for sign in (1, -1):
            result = spiral(self.outer, 0, 96, sign)
            self.assertEqual(result.status, "ok", result.info)
            segments = result.curve.segments
            for a, b in segments:
                self.assertIn(a["face"], self.outer.faces)
                for p in (a, b):
                    np.testing.assert_allclose(p["weights"] @ self.mesh.xyz[self.mesh.triangles[p["face"]]],
                                               p["xyz"], atol=1e-11)
            for a, b in zip(segments, segments[1:]):
                np.testing.assert_allclose(a[1]["xyz"], b[0]["xyz"], atol=1e-11)
            points = np.array([a["xyz"] for a, b in segments] + [segments[-1][1]["xyz"]])
            x, y, z = points.T
            axis = np.interp(z, np.arange(0, 61, 10), 7*np.sin(np.pi*np.arange(7)/6))
            theta = np.unwrap(np.arctan2(y/0.82, x-axis))
            windings.append((theta[-1]-theta[0])/(2*np.pi))
            np.testing.assert_allclose(points[[0, -1]], self.mesh.xyz[[0, 96]], atol=1e-11)
        self.assertAlmostEqual(abs(windings[0]), 1)
        self.assertAlmostEqual(windings[0], -windings[1])

    def test_cut_rejects_spiral_and_bad_anchors_are_diagnostic(self):
        self.assertEqual(spiral(self.cut, 0, 96, 1).status, "invalid_surface")
        self.assertEqual(spiral(self.outer, 0, 1, 1).status, "no_chart")

    def test_sampled_sweep_tracks_each_layer_separately(self):
        graph = scan(self.whole, [0, 0, 1], [13, 27, 44])
        self.assertEqual([len(h["curves"]) for h in graph["levels"]], [3, 3, 3])
        for slab in graph["slabs"]:
            self.assertEqual(len(slab["regions"]), 3)
            self.assertTrue(all(len(r["lower"]) == len(r["upper"]) == 1 for r in slab["regions"]))

    def test_queries_use_original_face_ids_in_subregions(self):
        s = section(self.inner, [0, 0, 1], 25)
        self.assertTrue(all(a["face"] in self.inner.faces for a, b in s.curves[0].segments))

    def test_uv_to_original_surface_and_paired_seam(self):
        wrap = auto_spiral(self.outer, [0,0,1], [1,0,0], 1)
        self.assertEqual(wrap.status, "ok")
        for u, v in [(0.27,0.81), (0,0), (1,1), (0.53,0), (0.53,1)]:
            point = wrap.at_uv(u,v)
            i = np.flatnonzero(wrap.faces == point["face"])[0]
            recovered = np.array(point["weights"]) @ wrap.uv[i]
            np.testing.assert_allclose(recovered, [u,v], atol=1e-10)
        np.testing.assert_allclose(wrap.at_uv(0.53,0)["xyz"], wrap.at_uv(0.53,1)["xyz"], atol=1e-9)

    def test_reordered_anonymous_rotated_surfaces(self):
        rng = np.random.default_rng(732)
        v = rng.permutation(len(self.mesh.xyz))
        t = self.mesh.triangles[rng.permutation(len(self.mesh.triangles))]
        inv = np.argsort(v)
        rotation, _ = np.linalg.qr(rng.normal(size=(3,3)))
        if np.linalg.det(rotation) < 0:
            rotation[:,0] *= -1
        origin = np.array([110,-21,73])
        xyz = self.mesh.xyz[v] @ rotation.T + origin
        model = Patch(triangle_mesh(xyz, inv[t]))
        axis, outward = rotation[:,2], rotation[:,0]
        cut = section(model, axis, 35+np.dot(origin, axis))
        rel = nesting(cut)["relations"]
        self.assertEqual(len(rel), 1)
        from surface.queries import component_at
        for name, radius in [("outer",38),("inner",32)]:
            shell = component_at(model, cut.curves[rel[0][name]].brief()["seedFace"])
            w = auto_spiral(shell, axis, outward, 1)
            self.assertEqual(w.status, "ok", w.info)
            self.assertEqual(w.info["positive"], "right_hand_start_to_end")
            p = (np.array([a["xyz"] for a,b in w.curve.segments]+[w.curve.segments[-1][1]["xyz"]])
                 - origin) @ rotation
            np.testing.assert_allclose(p[0], [radius,0,0], atol=1e-9)
            np.testing.assert_allclose(p[-1], [radius,0,60], atol=1e-9)
            shift = np.interp(p[:,2], np.arange(0,61,10), 7*np.sin(np.pi*np.arange(7)/6))
            theta = np.unwrap(np.arctan2(p[:,1]/0.82, p[:,0]-shift))
            self.assertAlmostEqual(theta[-1]-theta[0], 2*np.pi)

    def test_overlapping_closed_layers_do_not_invent_order(self):
        patch = Patch(sleeves(((32,False),(32,False))))
        cut = section(patch, [0,0,1], 33)
        self.assertIn("coincident", nesting(cut)["relations"][0])

    def test_thin_patch_chart_refinement_keeps_original_surface_addresses(self):
        mesh = sleeves(((13,False),), n=12, rows=1)
        w = spiral(Patch(mesh), 0, 18, 1)
        self.assertEqual(w.status, "ok", w.info)
        self.assertEqual(w.info["chartSubdivision"], 1)
        for segment in w.curve.segments:
            for p in segment:
                self.assertLess(p["face"], len(mesh.triangles))
                np.testing.assert_allclose(np.array(p["weights"]) @ mesh.xyz[mesh.triangles[p["face"]]],
                                           p["xyz"], atol=1e-11)
        for v in (0, 1):
            p = w.at_uv(0.4, v)
            np.testing.assert_allclose(np.array(p["weights"]) @ mesh.xyz[mesh.triangles[p["face"]]],
                                       p["xyz"], atol=1e-11)
        np.testing.assert_allclose(w.at_uv(0.4, 0)["xyz"], w.at_uv(0.4, 1)["xyz"], atol=1e-10)


class Counterexamples(unittest.TestCase):
    def test_reeb_annulus_preserves_split_merge_parallel_arcs_and_plateaus(self):
        from surface.reeb import reeb
        xy = [(-2,-2),(2,-2),(2,2),(-2,2),(-1,-1),(1,-1),(1,1),(-1,1)]
        tris = []
        for i in range(4):
            j = (i+1)%4
            tris.extend([[i,j,j+4], [i,j+4,i+4]])
        p = Patch(triangle_mesh([(x,y,0) for x,y in xy], tris))
        graph = reeb(p,[1,0,0])
        self.assertEqual(graph["cycles"],1)
        self.assertEqual([(x["height"],x["in"],x["out"]) for x in graph["nodes"]],
                         [(-2,0,1),(-1,1,2),(1,2,1),(2,1,0)])
        self.assertEqual(len(graph["arcs"]),4)
        flat = reeb(p,[0,0,1])
        self.assertEqual((len(flat["nodes"]),len(flat["arcs"]),flat["cycles"]), (1,0,0))

    def test_reeb_keeps_coincident_layers_and_intrinsic_field(self):
        from surface.reeb import reeb, reeb_distance
        m = sleeves(((10,False),(10,False)), n=8, rows=3)
        p = Patch(m)
        graph = reeb(p,[0,0,1])
        self.assertEqual((len(graph["arcs"]),len(graph["nodes"])),(2,4))
        with self.assertRaises(SurfaceError):
            reeb_distance(p,0)
        graph = reeb_distance(p.component(0),0)
        self.assertGreaterEqual(len(graph["nodes"]),2)
    def test_parallel_edges_with_identical_vertex_ids(self):
        src = """surface 1
vertex a = [0,0,0]
vertex b = [1,0,0]
vertex c = [0,1,0]
vertex d = [0,0,1]
edge e = a -> b
edge separate = a -> b
edge bc = b -> c
edge ca = c -> a
edge ad = a -> d
edge db = d -> b
face first = [+e,+bc,+ca]
face second = [-separate,+ad,+db]
assert count(across(model,first,0).faces) == 0
assert count(components(model)) == 2
"""
        m, _ = execute(src)
        self.assertEqual(len(m.data["edges"]), 6)

    def test_multiple_faces_on_edge(self):
        mesh = triangle_mesh(np.eye(5, 3), [[0,1,2], [1,0,3], [0,1,4]])
        p = Patch(mesh)
        self.assertEqual(p.across(0, 0)["faces"], [1,2])
        self.assertFalse(p.report["manifold"])
        self.assertEqual(len(p.report["nonManifoldEdges"]), 1)

    def test_pinched_vertex(self):
        m = triangle_mesh(np.eye(5, 3), [[0,1,2], [0,3,4]])
        self.assertIn(0, Patch(m).report["splitFanVertices"])

    def test_mobius_strip(self):
        n = 15
        p, tris = [], []
        for i in range(n):
            t = i*2*np.pi/n
            for s in (-0.1, 0.1):
                p.append([(1+s*math.cos(t/2))*math.cos(t), (1+s*math.cos(t/2))*math.sin(t),
                          s*math.sin(t/2)])
            a, b = 2*i, 2*i+1
            c, d = (a+2, a+3) if i+1 < n else (1, 0)
            tris.extend([[a,c,b], [c,d,b]])
        report = Patch(triangle_mesh(p, tris)).report
        self.assertTrue(report["manifold"])
        self.assertEqual(report["chi"], 0)
        self.assertFalse(report["orientable"] or report["annulus"])

    def test_surface_with_reversed_winding_is_still_orientable(self):
        base = sleeves(((12, False),))
        t = base.triangles.copy()
        t[::3] = t[::3, ::-1]
        patch = Patch(triangle_mesh(base.xyz, t))
        self.assertTrue(patch.report["annulus"])
        result = spiral(patch, 0, 96, 1)
        self.assertEqual(result.status, "ok", result.info)

    def test_coplanar_face_and_isolated_point(self):
        p = Patch(triangle_mesh(np.eye(3), [[0,1,2]]))
        self.assertEqual(section(p, [1,1,1], 1/np.sqrt(3)).coplanar, [0])
        self.assertEqual(section(p, [1,0,0], 1).isolated, [0])

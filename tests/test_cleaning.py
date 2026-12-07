from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from surface.cleaning import sediment_tile
from surface.language import execute
from surface.material import png
from surface.model import SurfaceError
from surface.texture_set import export_set, replay_set
from surface.texture_source import build_source, TextureTile
from surface.weathering import bake_stack, layer, verify_stack, wipe_pass
from tests.test_material_stack import clean


def pixels(raw):
    return np.array(Image.open(BytesIO(raw)))


def panel():
    mesh = clean()
    yy, xx = np.ogrid[-1:1:96j, -1:1:96j]
    concentration = np.clip((.83 - np.hypot(xx, yy)) * 8, 0, 1)
    source = build_source({"coverage": png(Image.fromarray(np.uint8(255 * concentration)))}, 26, {"origin": "panel fixture"})
    records = {"patch": source}
    for name, effect, roughness in (("template", "stain", .7), ("scale", "mineral", .88),
                                    ("fingers", "oil", .17), ("grooves", "scratch", .63), ("fresh", "stain", .5)):
        records[name] = layer(effect, ["face"], "surface", [], "patch", "#603726", .95, .8, 26, 1, roughness, .3, .08, 17)
    mesh.records.update({k: {"source": "panel fixture", "value": v} for k, v in records.items()})
    execute("""surface 5
let residue = dried_deposit(saved("template"),0.9,0.65)
record film = residue.film
record rim = residue.rim
record grains = residue.grains
record cloth = wipe_pass({"targets":["face"],"removes":{"film":0.98,"rim":0.65,"grains":0.2,"scale":0.5,"fingers":1},"normal":[0,1,0],"up":[0,0,-1],"path":[[0.07,0.25],[0.46,0.54],[0.92,0.66]],"width_mm":24,"seed":5,"sheen":0.25})
""", mesh)
    return mesh


class CleaningTests(unittest.TestCase):
    def test_grain_spacing_has_no_cell_period_in_clustered_mode(self):
        m=panel();template=m.records["grains"]["value"]
        coverage=np.zeros((320,320),np.uint8);coverage[12:-12,12:-12]=255
        tile=TextureTile(build_source({"coverage":png(Image.fromarray(coverage))},32,{}))
        def field(layout,seed=108):
            spec={**template,"periodMm":32.,"grainMm":.51,"grainLayout":layout,"seed":seed}
            return sediment_tile(tile,spec,[0,1]).maps["coverage"][24:-24,24:-24]
        clusters=field("clustered")
        np.testing.assert_array_equal(clusters,field("clustered"))
        self.assertFalse(np.array_equal(clusters,field("clustered",109)))
        # A regular grid produces a Fourier peak at its cell pitch even with jittered centers.
        cycle=np.exp(2j*np.pi*np.arange(clusters.shape[1])/(.51*2.35/.1))
        def peak(image):
            return abs(image.sum(axis=0)@cycle)/image.sum()
        self.assertGreater(peak(field("stratified")),.30)
        self.assertLess(peak(clusters),.13)

    def test_surface_language_cross_layer_removal_and_exact_replay(self):
        m = panel()
        order = ["grooves", "film", "rim", "grains", "scale", "fingers", "cloth", "fresh"]
        def bake(names):
            return bake_stack(m, m.records, "factory", names, 0, 12, 16)
        before = bake([k for k in order if k != "cloth"])
        after = bake(order)
        self.assertTrue(verify_stack(m, after)["passed"])
        spec = m.records["cloth"]["value"]
        contact = pixels(after["layerMasks"]["cloth"]) / 255.
        for name, fraction in spec["removes"].items():
            a = pixels(before["layerMasks"][name])
            b = pixels(after["layerMasks"][name])
            self.assertLess(np.abs(a * (1 - contact * fraction) - b).max(), 1.6, name)
            self.assertGreater(after["layerStats"][name]["removedAreaMm2"], 0, name)
        for name in ("grooves", "fresh"):
            self.assertEqual(after["layerMasks"][name], before["layerMasks"][name])
        for prop in ("albedo", "normal", "relief", "metalRough"):
            self.assertNotEqual(after[prop], before[prop])
        np.testing.assert_array_equal(pixels(after["metalRough"])[:, :, 0], pixels(before["metalRough"])[:, :, 0])
        m.records["used"] = {"source": "test", "value": after}
        with TemporaryDirectory() as tmp:
            z = Path(tmp) / "material.zip"
            export_set(m, "used", z)
            rebuilt = clean()
            self.assertTrue(replay_set(rebuilt, z)["matched"])
            self.assertEqual(rebuilt.records["used"]["value"]["normal"], after["normal"])
        m.records["cloth"]["value"] = {**spec, "enabled": False}
        restored = bake(order)
        for key in ("albedo", "metalRough", "normal", "relief", "wearMask", "layerMasks"):
            self.assertEqual(before[key], restored[key])

    def test_overlapping_cloths_compose_and_invalid_dependencies_fail(self):
        m = panel()
        first = m.records["cloth"]["value"]
        spec = {**first, "removes": {"film": .6}}
        m.records["second"] = {"source": "fixture", "value": spec}
        order = ["film", "rim", "grains", "scale", "fingers"]
        def bake(names):
            return bake_stack(m, m.records, "factory", names, 0, 12, 16)
        before = pixels(bake(order)["layerMasks"]["film"])
        after = bake(order + ["cloth", "second"])
        contact = pixels(after["layerMasks"]["cloth"]) / 255.
        expected = before * (1 - first["removes"]["film"] * contact) * (1 - .6 * contact)
        self.assertLess(np.abs(expected - pixels(after["layerMasks"]["film"])).max(), 2.)
        for target, names in (("grooves", ["grooves", "second"]), ("fresh", ["second", "fresh"]), ("absent", ["second"])):
            m.records["second"]["value"] = {**spec, "removes": {target: .9}}
            with self.assertRaises(SurfaceError):
                bake(names)
        with self.assertRaises(SurfaceError):
            wipe_pass(["face"], {"scale": 1}, [[.5, .1], [.5, .1]], [0, 1, 0], [0, 0, -1], 10)

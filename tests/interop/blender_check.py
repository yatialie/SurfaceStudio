"""Execute with Blender --background --factory-startup --python-exit-code 1."""
import json
import sys
from pathlib import Path
import bpy


def examine(check_seam):
    triangles = 0
    area = 0.0
    seam = [set(), set()]
    low, high = [float("inf")]*3,[-float("inf")]*3
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue
        mesh = obj.data
        for vertex in mesh.vertices:
            pos = obj.matrix_world @ vertex.co
            for i in range(3):
                low[i]=min(low[i],pos[i])
                high[i]=max(high[i],pos[i])
        mesh.calc_loop_triangles()
        uv = mesh.uv_layers.active
        assert uv is not None, "Importer did not create UV0"
        for tri in mesh.loop_triangles:
            coords = [uv.data[i].uv.copy() for i in tri.loops]
            a,b,c = coords
            area += abs((b.x-a.x)*(c.y-a.y)-(c.x-a.x)*(b.y-a.y))*0.5
            triangles += 1
            if check_seam:
                for loop, coord in zip(tri.loops, coords):
                    if abs(coord.y) < 1e-6 or abs(coord.y-1) < 1e-6:
                        pos = obj.matrix_world @ mesh.vertices[mesh.loops[loop].vertex_index].co
                        seam[round(coord.y)].add(tuple(round(v,5) for v in pos))
    if check_seam:
        assert abs(area-1) < 2e-5, f"UV area {area}"
        assert len(seam[0]) >= 2 and seam[0] == seam[1], "Paired seam vertices diverged"
    return dict(triangles=triangles, uvArea=area, seamPoints=len(seam[0]),
                sortedExtentsMetres=sorted(b-a for a,b in zip(low,high)))


folder = Path(sys.argv[sys.argv.index("--")+1])
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(folder/"chart.glb"))
chart = examine(True)
bpy.ops.export_scene.fbx(filepath=str(folder/"chart.fbx"), object_types={'MESH'}, bake_anim=False)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.obj_import(filepath=str(folder/"full.obj"))
full = examine(False)
expected = json.loads((folder/"expected.json").read_text(encoding="utf-8-sig"))
assert full["triangles"] == expected["fullTriangles"]
assert chart["triangles"] == expected["chartTriangles"]
(folder/"blender.json").write_text(json.dumps(dict(version=bpy.app.version_string,
                                       chart=chart, full=full), indent=2), encoding="utf-8")

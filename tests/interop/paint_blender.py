"""Check the material links and render the submitted GLB in a clean Blender process."""
import json
import struct
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector


args=sys.argv[sys.argv.index("--")+1:]
source,output,report=[Path(x).resolve() for x in args[:3]]
views=json.loads(Path(args[3]).read_text(encoding="utf-8")) if len(args)>3 else {}
raw=source.read_bytes()
doc=json.loads(raw[20:20+struct.unpack_from("<I",raw,12)[0]])
material_names={m["name"] for m in doc["materials"]}
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(source))
meshes=[o for o in bpy.context.scene.objects if o.type=="MESH"]
painted=[m for m in bpy.data.materials if m.node_tree and any(n.type=="TEX_IMAGE" for n in m.node_tree.nodes)]
assert len(painted)==1
mat=painted[0]
textures={n.image.name:list(n.image.size) for n in mat.node_tree.nodes if n.type=="TEX_IMAGE"}
shader=next(n for n in mat.node_tree.nodes if n.type=="BSDF_PRINCIPLED")
assert all(shader.inputs[k].is_linked for k in ("Base Color","Roughness","Metallic"))
has_normal=any("normalTexture" in m for m in doc["materials"])
assert shader.inputs["Normal"].is_linked==has_normal
all_faces=sum(len(o.data.polygons) for o in meshes)
whole=[o.matrix_world@v.co for o in meshes for v in o.data.vertices]
scene=bpy.context.scene
camdata=bpy.data.cameras.new("Inspection");cam=bpy.data.objects.new("Inspection",camdata)
scene.collection.objects.link(cam);scene.camera=cam;camdata.type="ORTHO"
scene.world=bpy.data.worlds.new("Studio");scene.world.use_nodes=True
bg=scene.world.node_tree.nodes.get("Background");bg.inputs[0].default_value=(.15,.18,.24,1);bg.inputs[1].default_value=.45
scene.render.engine="CYCLES";scene.cycles.samples=16;scene.cycles.use_denoising=True
scene.render.resolution_percentage=100;scene.render.image_settings.file_format="PNG"
lights=[]
for i in range(3):
    light=bpy.data.lights.new(str(i),"AREA");light.shape="DISK"
    ob=bpy.data.objects.new(str(i),light);scene.collection.objects.link(ob);lights.append(ob)


def render(points,direction,width,height,file):
    low=Vector([min(v) for v in zip(*points)]);high=Vector([max(v) for v in zip(*points)])
    ctr=(low+high)/2;scale=max(high-low)
    view=Vector(direction).normalized()
    cam.location=ctr+view*scale*3
    cam.rotation_euler=(ctr-cam.location).to_track_quat("-Z","Y").to_euler()
    inv=cam.rotation_euler.to_matrix().transposed()
    projected=[inv@(v-ctr) for v in points]
    dx=max(v.x for v in projected)-min(v.x for v in projected)
    dy=max(v.y for v in projected)-min(v.y for v in projected)
    camdata.ortho_scale=max(dx,dy*width/height)*1.12
    for ob,offset,power in zip(lights,[view+Vector((-.8,-.3,1)),view+Vector((1,.3,.3)),-view+Vector((.2,.3,1.3))],
                               [52,23,46]):
        ob.data.size=scale*1.4;ob.data.energy=power*scale**2
        ob.location=ctr+offset*scale
        ob.rotation_euler=(ctr-ob.location).to_track_quat("-Z","Y").to_euler()
    scene.render.resolution_x=width;scene.render.resolution_y=height
    scene.render.filepath=str(file);bpy.ops.render.render(write_still=True)


render(whole,views.get("whole",(.12,-1,.08)),620,740,output.with_name("blender-character.png"))
patch=[];paint_faces=0
for o in meshes:
    slots=list(o.data.materials)
    keep=set()
    for p in o.data.polygons:
        material=slots[p.material_index] if slots else None
        if material and material.name in material_names:
            keep.add(p.index)
        if material==mat:
            paint_faces+=1
            patch.extend(o.matrix_world@o.data.vertices[i].co for i in p.vertices)
    if not keep:
        o.hide_render=True;continue
    if len(keep)<len(o.data.polygons):
        bm=bmesh.new();bm.from_mesh(o.data);bm.faces.ensure_lookup_table()
        bmesh.ops.delete(bm,geom=[f for f in bm.faces if f.index not in keep],context="FACES")
        bm.to_mesh(o.data);bm.free();o.data.update()
assert patch
render(patch,views.get("detail",(.09,-.67,-.79)),1010,550,output)
render(patch,views.get("reverse",(.09,.91,.45)),1010,550,output.with_name("blender-reverse.png"))
report.write_text(json.dumps({"blender":bpy.app.version_string,"importedPolygons":all_faces,"paintedTriangles":paint_faces,
                   "material":mat.name,"images":textures,"baseColor":True,"metallic":True,"roughness":True,
                   "normal":has_normal},ensure_ascii=False,indent=2),encoding="utf-8")

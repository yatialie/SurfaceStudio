"""Open the delivered GLB in Blender, check the shader and render the full piece and the front lip."""
import argparse
import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector


p=argparse.ArgumentParser();p.add_argument("glb",type=Path);p.add_argument("out",type=Path)
p.add_argument("inspection",type=Path)
args=p.parse_args(sys.argv[sys.argv.index("--")+1:]);out=args.out.resolve()
out.mkdir(parents=True,exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(args.glb.resolve()))
props=[o for o in bpy.context.scene.objects if o.type=="MESH"]
data=json.loads(args.inspection.read_text(encoding="utf-8"))
polys=sum(len(o.data.polygons) for o in props)
uv=sum(len(o.data.uv_layers.active.data) for o in props)
world=[o.matrix_world@v.co for o in props for v in o.data.vertices]
lo=Vector([min(v[i] for v in world) for i in range(3)]);hi=Vector([max(v[i] for v in world) for i in range(3)])
assert polys==data["triangles"] and uv==3*polys
materials={m for o in props for m in o.data.materials}
assert len(materials)==1
material=materials.pop()
shader=next(n for n in material.node_tree.nodes if n.type=="BSDF_PRINCIPLED")


def sources(socket):
    found=[]
    for link in socket.links:
        node=link.from_node
        if node.type=="TEX_IMAGE":found.append(node.image.name)
        else:
            for pin in node.inputs:
                if pin.is_linked:found.extend(sources(pin))
    return sorted(set(found))


links={name:sources(shader.inputs[name]) for name in ("Base Color","Roughness","Metallic","Normal")}
assert all(len(v)==1 for v in links.values()) and links["Roughness"]==links["Metallic"]
assert len({v[0] for v in links.values()})==3
maps={i.name:{"size":list(i.size),"colorSpace":i.colorspace_settings.name,"packed":bool(i.packed_file)}
      for i in bpy.data.images if i.name in {v[0] for v in links.values()}}
assert all(m["size"]==[data["resolution"]]*2 and m["packed"] for m in maps.values())
assert maps[links["Base Color"][0]]["colorSpace"]=="sRGB"
assert all(maps[links[k][0]]["colorSpace"]=="Non-Color" for k in ("Roughness","Metallic","Normal"))

scene=bpy.context.scene
studio=bpy.data.collections.new("Inspection studio");scene.collection.children.link(studio)


def add(obj):
    studio.objects.link(obj)
    return obj


def aim(obj,point):
    obj.rotation_euler=(Vector(point)-obj.location).to_track_quat("-Z","Y").to_euler()


def light(name,position,energy,size,color):
    lamp=bpy.data.lights.new(name,"AREA");lamp.energy=energy;lamp.shape="DISK";lamp.size=size;lamp.color=color
    obj=add(bpy.data.objects.new(name,lamp));obj.location=position;aim(obj,(0,0,.40))


light("Softbox · left",(-1.3,-1.65,2.35),115,1.65,(1,.88,.75))
light("Softbox · front",(1.0,-1.8,1.5),78,1.5,(.84,.91,1))
light("Edge light",(.65,1.3,1.9),110,1.15,(1,.94,.84))
scene.world=bpy.data.worlds.new("Soft studio world");scene.world.use_nodes=True
scene.world.node_tree.nodes.get("Background").inputs[0].default_value=(.38,.40,.43,1)
scene.world.node_tree.nodes.get("Background").inputs[1].default_value=.55
bpy.ops.mesh.primitive_plane_add(size=200,location=(0,0,lo.z-.0005))
floor=bpy.context.object;floor.name="Studio floor";floor.users_collection[0].objects.unlink(floor);studio.objects.link(floor)
fm=bpy.data.materials.new("Studio floor");fm.diffuse_color=(.16,.18,.19,1);floor.data.materials.append(fm)
cam=add(bpy.data.objects.new("Desk inspection",bpy.data.cameras.new("Desk inspection")));scene.camera=cam
cam.data.type="ORTHO";cam.data.clip_start=.002
scene.render.engine="CYCLES";scene.cycles.samples=24;scene.cycles.use_denoising=True
scene.render.resolution_percentage=100;scene.render.image_settings.file_format="PNG"


def camera(target,offset,span,w,h):
    cam.location=Vector(target)+Vector(offset);aim(cam,target);cam.data.ortho_scale=span
    scene.render.resolution_x=w;scene.render.resolution_y=h


def render(file):
    scene.render.filepath=str(out/file);bpy.ops.render.render(write_still=True)


def hero():
    camera((0,-.015,.41),(1.08,-2.25,1.10),1.54,1080,810)


hero();render("desk.png")
point=data["frontPointBlenderMetres"]
camera((point[0],point[1]+.043,point[2]-.011),(.14,-.36,.24),.255,1024,690)
render("bevel.png")
hero()
credit=bpy.data.texts.new("Asset credits");credit.write(data["credit"])
bpy.ops.object.select_all(action="DESELECT")
for o in props:o.select_set(True)
bpy.context.view_layer.objects.active=props[0]
for area in bpy.context.screen.areas:
    if area.type=="VIEW_3D":
        area.spaces.active.region_3d.view_perspective="CAMERA"
        area.spaces.active.shading.color_type="TEXTURE"
        area.spaces.active.shading.type="MATERIAL"
bpy.ops.file.pack_all();scene.render.filepath="//desk.png"
bpy.context.preferences.filepaths.save_version=0
blend=out/"Desk-PBR.blend";bpy.ops.wm.save_as_mainfile(filepath=str(blend))
bpy.ops.wm.open_mainfile(filepath=str(blend))
assert all(bpy.data.images[k].packed_file for k in maps)
report={"blender":bpy.app.version_string,"input":args.glb.name,"triangles":polys,"uvLoops":uv,
        "dimensionsMetres":list(hi-lo),"shader":links,"maps":maps,"reopenedBlendWithPackedMaps":True}
(out/"blender.json").write_text(json.dumps(report,indent=2),encoding="utf-8")

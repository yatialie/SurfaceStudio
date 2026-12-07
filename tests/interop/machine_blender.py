"""Direct import and physical checks in Blender; photography is separate from the game model."""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix,Vector


folder=Path(sys.argv[sys.argv.index("--")+1]).resolve()
spec=json.loads((folder/"inspection.json").read_text(encoding="utf-8"))
out=folder/"blender";out.mkdir(exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True);bpy.ops.import_scene.gltf(filepath=spec["glb"])
scene=bpy.context.scene;objects=[o for o in scene.objects if o.type=="MESH"]
tris=sum(len(o.data.polygons) for o in objects);loops=sum(len(o.data.uv_layers.active.data) for o in objects)
assert tris==spec["triangles"] and loops==3*tris
mat={m for o in objects for m in o.data.materials}.pop()
bs=next(n for n in mat.node_tree.nodes if n.type=="BSDF_PRINCIPLED")


def images(socket):
    found=[]
    for link in socket.links:
        n=link.from_node
        if n.type=="TEX_IMAGE":found.append(n.image.name)
        else:
            for pin in n.inputs:
                if pin.is_linked:found+=images(pin)
    return sorted(set(found))


links={k:images(bs.inputs[k]) for k in ("Base Color","Roughness","Metallic","Normal")}
assert links["Roughness"]==links["Metallic"] and all(len(v)==1 for v in links.values())
maps={n:{"size":list(bpy.data.images[n].size),"space":bpy.data.images[n].colorspace_settings.name,"packed":bool(bpy.data.images[n].packed_file)}
      for n in {v[0] for v in links.values()}}
assert len(maps)==3 and all(v["size"]==[4096,4096] and v["packed"] for v in maps.values())
assert maps[links["Base Color"][0]]["space"]=="sRGB" and all(maps[links[k][0]]["space"]=="Non-Color" for k in ("Roughness","Metallic","Normal"))
movements=[]
for parent,child in spec["pairs"]:
    p=bpy.data.objects[parent];grip=bpy.data.objects[child];assert grip.parent==p
    before={o.name:o.matrix_world.copy() for o in objects};pivot=before[parent].translation.copy()
    sweep=Matrix.Translation(pivot)@Matrix.Rotation(math.radians(30),4,"Z")@Matrix.Translation(-pivot)
    p.matrix_world=sweep@before[parent];bpy.context.view_layer.update()
    follow=(grip.matrix_world.translation-sweep@before[child].translation).length
    motion=(grip.matrix_world.translation-before[child].translation).length
    subtree=set(p.children_recursive)|{p}
    still=max(((o.matrix_world.translation-before[o.name].translation).length for o in objects if o not in subtree),default=0.)
    assert follow<1e-5 and still<1e-5 and motion>.01
    movements.append(dict(parent=parent,handle=child,angleDegrees=30,handleTravelMm=motion*1000,followErrorMm=follow*1000,otherMovementMm=still*1000))
    p.matrix_world=before[parent];bpy.context.view_layer.update()


def source_axis(value):
    x,y,z=value;return Vector((x,-z,y))


center=source_axis(spec["centerMm"])/1000;axis=source_axis(spec["outward"]);up=source_axis(spec["vertical"])
right=source_axis(spec["horizontal"]);hitCount=0;max_error=0;graph=bpy.context.evaluated_depsgraph_get()
for i in range(25):
    for j in range(15):
        pt=center+right*((i+.5)/25-.5)*spec["sizeMm"][0]/1000+up*((j+.5)/15-.5)*spec["sizeMm"][1]/1000
        hit,point,normal,index,object_,matrix=scene.ray_cast(graph,pt+axis*.65,-axis)
        assert hit and object_.name==spec["rightPanelNode"],(object_.name if hit else None,pt)
        err=(point-pt).length*1000;assert err<.05,err
        hitCount+=1;max_error=max(max_error,err)
lo=[min((o.matrix_world@v.co)[i] for o in objects for v in o.data.vertices) for i in range(3)]
hi=[max((o.matrix_world@v.co)[i] for o in objects for v in o.data.vertices) for i in range(3)]
mid=(Vector(lo)+Vector(hi))*.5;span=max(b-a for a,b in zip(lo,hi))
studio=bpy.data.collections.new("Inspection studio");scene.collection.children.link(studio)


def place_camera(target,offset,width):
    cam.location=target+Vector(offset)
    cam.rotation_euler=(target-cam.location).to_track_quat("-Z","Y").to_euler();cam.data.ortho_scale=width


def area(name,offset,power,width,height,color):
    d=bpy.data.lights.new(name,"AREA");d.energy=power*span**2;d.shape="RECTANGLE";d.size=width*span;d.size_y=height*span;d.color=color
    o=bpy.data.objects.new(name,d);studio.objects.link(o);o.location=mid+Vector(offset)*span
    o.rotation_euler=(mid-o.location).to_track_quat("-Z","Y").to_euler()


area("Large warm softbox",(-1.2,-1.8,2.1),165,1.45,1.8,(1,.89,.76))
area("Tall reflection strip",(1.5,-.5,.95),95,.42,1.95,(.80,.91,1))
area("Rear edge strip",(-.15,1.1,1.65),125,1.85,.4,(1,.95,.84))
scene.world=bpy.data.worlds.new("Studio");scene.world.use_nodes=True
bg=scene.world.node_tree.nodes.get("Background");bg.inputs[0].default_value=(.36,.42,.48,1);bg.inputs[1].default_value=.55
bpy.ops.mesh.primitive_plane_add(size=100, location=(0,0,lo[2]-.0006));floor=bpy.context.object;floor.name="Inspection floor"
floor.users_collection[0].objects.unlink(floor);studio.objects.link(floor)
fm=bpy.data.materials.new("Graphite floor");fm.use_nodes=True;fm.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value=(.095,.115,.12,1)
floor.data.materials.append(fm)
cam=bpy.data.objects.new("Inspection camera",bpy.data.cameras.new("Inspection camera"));studio.objects.link(cam);scene.camera=cam;cam.data.type="ORTHO";cam.data.clip_start=.001
scene.render.engine="CYCLES";scene.cycles.samples=32;scene.cycles.use_denoising=True;scene.render.resolution_percentage=100
scene.render.image_settings.file_format="PNG";scene.render.resolution_x=1024;scene.render.resolution_y=760
def hero():place_camera(mid,Vector((1.45,-2.35,1.03))*span,span*1.49)
def render(n):scene.render.filepath=str(out/n);bpy.ops.render.render(write_still=True)
hero();render("machine.png")
place_camera(center,axis*.32+Vector((0,-.095,.045)),.088);scene.render.resolution_x=920;scene.render.resolution_y=572;render("print.png")
weather_report={}
if spec.get("weather"):
    import numpy as np
    from mathutils.bvhtree import BVHTree
    vertices=[];polygons=[]
    for obj in objects:
        start=len(vertices);vertices.extend([obj.matrix_world@v.co for v in obj.data.vertices])
        polygons.extend([tuple(start+i for i in poly.vertices) for poly in obj.data.polygons])
    tree=BVHTree.FromPolygons(vertices,polygons,all_triangles=True)
    probes=np.load(folder/"ao-probes.npy");reference=[]
    for row in probes:
        pt=source_axis(row[:3])/1000;n=source_axis(row[3:6]);dirs=112;weight=0.;blocked=0.
        for i in range(dirs):
            z=1-2*(i+.5)/dirs;r=math.sqrt(1-z*z);phi=(i+.291)*math.pi*(3-math.sqrt(5))
            ray=Vector((r*math.cos(phi),r*math.sin(phi),z));cos=n.dot(ray)
            if cos<=0:continue
            weight+=cos
            loc,_,_,_=tree.ray_cast(pt+n*.000018,ray,spec["aoRadius"]/1000)
            if loc is not None:blocked+=cos
        reference.append(1-blocked/weight)
    truth=np.asarray(reference);measured=probes[:,-1];mae=float(np.mean(abs(truth-measured)));corr=float(np.corrcoef(truth,measured)[0,1])
    occlusion=[images(pin) for node in mat.node_tree.nodes for pin in node.inputs if pin.name=="Occlusion" and pin.is_linked]
    weather_report.update(aoReferenceSamples=len(truth),aoReferenceDirections=112,aoMeanAbsError=mae,aoCorrelation=corr,
                          aoNodeInputs=occlusion,radiusMm=spec["aoRadius"])
    points=np.load(folder/"detail-points.npz")
    views={}
    if "stain" in points:
        pos=points["stain"];sel=pos[pos[:,0]>=np.median(pos[:,0])];pt=source_axis(np.mean(sel,axis=0))/1000
        if "stainCenter" in spec:pt=source_axis(spec["stainCenter"])/1000
        # A close inspection camera fits in the open space between the tray and the downward spout.
        views["tray"]=(pt,Vector((.023,-.041,.061)),.154)
    if "chip" in points:
        delta=Vector((.74,-1,.39)).normalized();visible=[]
        for x in points["chip"]:
            p=source_axis(x)/1000;loc,_,_,_=tree.ray_cast(p+delta, -delta,1.01)
            if loc is not None and (loc-p).length<.0007:visible.append(list(p))
        if visible:
            pts=np.asarray(visible);worthy=(pts[:,1]<=np.percentile(pts[:,1],65))&(pts[:,2]>lo[2]+.075)
            cut=pts[worthy] if worthy.any() else pts
            if len(cut)>700:cut=cut[::int(np.ceil(len(cut)/700))]
            counts=np.sum(np.linalg.norm(cut[:,None]-cut[None,:],axis=2)<.012,axis=1)
            target=Vector(cut[np.argmax(counts)]);views["edge"]=(target,delta,.088)
    if "oil" in points:
        pts=points["oil"];side=pts[pts[:,0]>=np.median(pts[:,0])]
        views["touch"]=(source_axis(np.mean(side,axis=0))/1000,Vector((.5,-.7,.28)),.117)
    def detail_shots(tag):
        hero();scene.render.resolution_x=1024;scene.render.resolution_y=760;render(tag+"-hero.png")
        scene.render.resolution_x=920;scene.render.resolution_y=572
        for label,(pt,pos,lens) in views.items():place_camera(pt,pos,lens);render(tag+"-"+label+".png")
    detail_shots("used")
    prior=set(scene.objects);bpy.ops.import_scene.gltf(filepath=spec["baseGlb"])
    added=[o for o in scene.objects if o not in prior];clean=next(o.data.materials[0] for o in added if o.type=="MESH")
    for o in objects:o.data.materials[0]=clean
    for o in added:bpy.data.objects.remove(o,do_unlink=True)
    detail_shots("clean")
    for o in objects:o.data.materials[0]=mat
    bpy.ops.outliner.orphans_purge(do_recursive=True)
    weather_report["matchedCameraViews"]=["hero",*views]
hero();scene.render.resolution_x=1024;scene.render.resolution_y=760
txt=bpy.data.texts.new("Asset credits");txt.write(Path(spec.get("credit",folder.parent/"CREDIT.txt")).read_text(encoding="utf-8"))
for area_ in bpy.context.screen.areas:
    if area_.type=="VIEW_3D":
        area_.spaces.active.region_3d.view_perspective="CAMERA";area_.spaces.active.shading.type="MATERIAL"
bpy.context.preferences.filepaths.save_version=0;scene.render.filepath="//machine.png";bpy.ops.file.pack_all()
file=out/"Espresso-PBR.blend";bpy.ops.wm.save_as_mainfile(filepath=str(file));bpy.ops.wm.open_mainfile(filepath=str(file))
assert all(bpy.data.images[k].packed_file for k in maps)
(out/"verification.json").write_text(json.dumps({"blender":bpy.app.version_string,"triangles":tris,"uvLoops":loops,
   "meshObjects":len(objects),"maps":maps,"links":links,"reopened":True,"motions":movements,
   "printFirstHits":hitCount,"maxPrintSurfaceErrorMm":max_error,**weather_report},indent=2),encoding="utf-8")

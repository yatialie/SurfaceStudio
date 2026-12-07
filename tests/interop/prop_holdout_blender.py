"""Render the model-selected face sets and independently reopen the actual exported PBR asset."""
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector


def render_case(folder):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    output=folder/"blender";output.mkdir(exist_ok=True)
    cfg=folder/"review-input.json";review=json.loads(cfg.read_text(encoding="utf-8")) if cfg.is_file() else None
    source=json.loads((Path(review["reference"]) if review else folder/"sealed/source.json").read_text(encoding="utf-8"))
    audit=json.loads((folder/"audit.json").read_text(encoding="utf-8"))
    pack=np.load(folder/"visual.npz");xyz=pack["xyz"];tri=pack["tri"]
    conv=np.array([[1.,0,0],[0,0,-1],[0,1,0]])
    pose=np.eye(4);pose[:3,:3]=conv@np.array(source["basis"])@conv.T
    pose[:3,3]=conv@np.array(source["translationMm"])/1000
    world=Matrix(pose.tolist());scene=bpy.context.scene
    imported=[];record={"blender":bpy.app.version_string,"semanticPreview":"Agent record face IDs"}
    if review or audit["glb"]:
        glb=Path(review["glb"]) if review else folder/"session"/"exports"/audit["glb"]["file"]
        bpy.ops.import_scene.gltf(filepath=str(glb))
        imported=[o for o in scene.objects if o.type=="MESH"]
        count=sum(len(o.data.polygons) for o in imported)
        loops=sum(len(o.data.uv_layers.active.data) for o in imported)
        assert count==(review["triangles"] if review else len(tri)) and loops==3*count
        mat={m for o in imported for m in o.data.materials}.pop()
        shader=next(n for n in mat.node_tree.nodes if n.type=="BSDF_PRINCIPLED")
        def images(socket):
            result=[]
            for link in socket.links:
                node=link.from_node
                if node.type=="TEX_IMAGE":result.append(node.image.name)
                else:
                    for pin in node.inputs:
                        if pin.is_linked:result+=images(pin)
            return sorted(set(result))
        links={k:images(shader.inputs[k]) for k in ("Base Color","Metallic","Roughness","Normal")}
        assert all(len(v)==1 for v in links.values()) and links["Metallic"]==links["Roughness"]
        maps={name:{"size":list(bpy.data.images[name].size),"color":bpy.data.images[name].colorspace_settings.name,
                    "packed":bool(bpy.data.images[name].packed_file)} for name in {v[0] for v in links.values()}}
        assert len(maps)==3 and all(v["size"]==[4096,4096] and v["packed"] for v in maps.values())
        assert maps[links["Base Color"][0]]["color"]=="sRGB" and all(maps[links[k][0]]["color"]=="Non-Color" for k in ("Roughness","Metallic","Normal"))
        record.update(meshObjects=len(imported),triangles=count,uvLoops=loops,maps=maps,shader=links)
        if review:
            movements=[]
            for drawer,handle in review["movePairs"]:
                a=bpy.data.objects[drawer];b=bpy.data.objects[handle];assert b.parent==a
                before={o.name:o.matrix_world.translation.copy() for o in imported}
                origin=a.location.copy();a.location.y+=.05;bpy.context.view_layer.update()
                movement=a.matrix_world.translation-before[a.name];follow=b.matrix_world.translation-before[b.name]
                subtree=set(a.children_recursive)|{a}
                siblings=[o for o in imported if o not in subtree]
                still=max(((o.matrix_world.translation-before[o.name]).length for o in siblings),default=0.)
                assert abs(movement.length-.05)<1e-5 and (follow-movement).length<1e-5 and still<1e-5
                a.location=origin;bpy.context.view_layer.update()
                movements.append({"drawer":drawer,"handle":handle,"metres":movement.length,"otherNodesMaxMove":still})
            record["testedMovements"]=movements
            if folder.name=="E":
                bpy.ops.object.select_all(action="DESELECT")
                for o in list(scene.objects):o.select_set(True)
                bpy.ops.export_scene.fbx(filepath=str(output/"Cabinet.fbx"),use_selection=True,add_leaf_bones=False,bake_anim=False,
                                         axis_forward="-Z",axis_up="Y")
    cloud=xyz@conv.T;lo=cloud.min(0);hi=cloud.max(0);mid=(lo+hi)*.5;span=float(np.max(hi-lo))
    mesh=bpy.data.meshes.new("Declared regions");mesh.from_pydata(cloud.tolist(),[],tri.tolist());mesh.update()
    labels=bpy.data.objects.new("Geometry selected by the agent",mesh);scene.collection.objects.link(labels);labels.matrix_world=world
    for name,color in (("Other",(.16,.19,.22,1)),("Work surface",(.035,.51,.45,1)),("Drawer",(.73,.25,.09,1)),("Handle",(1.0,.69,.12,1))):
        m=bpy.data.materials.new(name);m.diffuse_color=color;m.use_nodes=True
        bs=m.node_tree.nodes.get("Principled BSDF");bs.inputs["Base Color"].default_value=color
        bs.inputs["Roughness"].default_value=.55;mesh.materials.append(m)
    mesh.polygons.foreach_set("material_index",np.ascontiguousarray(pack["labels"],dtype=np.int32))
    bpy.ops.mesh.primitive_plane_add(size=100);floor=bpy.context.object;floor.name="Inspection floor"
    floor.matrix_world=world@Matrix.Translation((0,0,float(lo[2]-.0005)))
    m=bpy.data.materials.new("Inspection floor");m.use_nodes=True
    m.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value=(.19,.21,.23,1);floor.data.materials.append(m)
    def light(name,delta,power,width,color):
        d=bpy.data.lights.new(name,"AREA");d.energy=power*span**2;d.shape="DISK";d.size=width*span;d.color=color
        o=bpy.data.objects.new(name,d);scene.collection.objects.link(o)
        q=Vector(mid+np.asarray(delta)*span)
        local=Matrix.Translation(q)@(Vector(mid)-q).to_track_quat("-Z","Y").to_matrix().to_4x4();o.matrix_world=world@local
    light("Key",(-1.2,-1.5,2.1),145,1.4,(1.,.9,.83));light("Fill",(1.5,-1.2,1.1),95,1.45,(.86,.93,1.))
    light("Rim",(.5,1.2,1.8),120,1.2,(1.,.96,.86))
    scene.world=bpy.data.worlds.new("Inspection environment");scene.world.use_nodes=True
    bg=scene.world.node_tree.nodes.get("Background");bg.inputs[0].default_value=(.40,.43,.47,1);bg.inputs[1].default_value=.55
    cam=bpy.data.objects.new("Inspection camera",bpy.data.cameras.new("Inspection camera"));scene.collection.objects.link(cam);scene.camera=cam
    cam.data.type="ORTHO";cam.data.clip_start=.002
    def camera(target,displacement,scale):
        q=Vector(target)+Vector(displacement)
        cam.matrix_world=world@Matrix.Translation(q)@(Vector(target)-q).to_track_quat("-Z","Y").to_matrix().to_4x4()
        cam.data.ortho_scale=scale
    def hero():
        eye=np.array([.93,-2.65,1.06]);eye/=np.linalg.norm(eye)
        right=np.cross([0.,0.,1.],eye);right/=np.linalg.norm(right);up=np.cross(eye,right)
        x=(cloud-mid)@right;y=(cloud-mid)@up
        target=mid+.5*(x.max()+x.min())*right+.5*(y.max()+y.min())*up
        camera(target,3*span*eye,1.15*max(np.ptp(x),np.ptp(y)*4/3))
    def render(name):
        scene.render.filepath=str(output/name);bpy.ops.render.render(write_still=True)
    scene.render.engine="CYCLES";scene.cycles.samples=14;scene.cycles.use_denoising=True
    scene.render.resolution_percentage=100;scene.render.resolution_x=760;scene.render.resolution_y=570
    scene.render.image_settings.file_format="PNG";hero()
    for o in imported:o.hide_render=True
    render("selection.png");bpy.data.objects.remove(labels,do_unlink=True)
    for o in imported:o.hide_render=False
    if imported:
        render("pbr.png")
        # Canonical position of the verified transition is stored in Blender coordinates.
        if (folder/"lip-camera.json").is_file():
            point=np.array(json.loads((folder/"lip-camera.json").read_text()))
            camera(point+np.array([0,.023,-.003]),(.11,-.33,.23),.155)
            render("lip.png");hero()
        txt=bpy.data.texts.new("Source credit");txt.write((folder/"CREDIT.txt").read_text(encoding="utf-8"))
        scene.render.filepath="//pbr.png"
        for area in bpy.context.screen.areas:
            if area.type=="VIEW_3D":
                area.spaces.active.region_3d.view_perspective="CAMERA";area.spaces.active.shading.type="MATERIAL"
        bpy.context.preferences.filepaths.save_version=0
        bpy.ops.file.pack_all();path=output/"Inspection.blend";bpy.ops.wm.save_as_mainfile(filepath=str(path))
        bpy.ops.wm.open_mainfile(filepath=str(path));assert all(bpy.data.images[k].packed_file for k in record["maps"])
        record["reopened"]=True
    (output/"verification.json").write_text(json.dumps(record,indent=2),encoding="utf-8")


for case in sys.argv[sys.argv.index("--")+1:]:
    render_case(Path(case).resolve())

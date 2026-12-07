"""Executed through Unreal MCP inside the local editor. JOB is supplied by Surface Studio."""
import builtins
import json
import math
from pathlib import Path
import time
import traceback

import unreal


def scene_lighting(actors):
    lights, volumes = [], []
    for a in actors:
        if isinstance(a,(unreal.Light,unreal.SkyLight)):
            component = a.get_component_by_class(unreal.LightComponentBase)
            if not component:
                continue
            loc,rot = a.get_actor_location(),a.get_actor_rotation()
            color = component.get_editor_property("light_color")
            values = {"actor":a.get_path_name(),"type":a.get_class().get_name(),"intensity":component.get_editor_property("intensity"),
                      "positionCm":[loc.x,loc.y,loc.z],"rotation":[rot.roll,rot.pitch,rot.yaw],
                      "color":[color.r,color.g,color.b],"visible":component.get_editor_property("visible")}
            for key in ("use_temperature","temperature","attenuation_radius","source_width","source_height",
                        "light_source_angle","cast_shadows","intensity_units"):
                if hasattr(component,key):
                    v = component.get_editor_property(key)
                    values[key] = v if isinstance(v,(bool,int,float)) else str(v)
            lights.append(values)
        elif isinstance(a,unreal.PostProcessVolume):
            pp=a.get_editor_property("settings")
            vals={"actor":a.get_path_name(),"priority":a.get_editor_property("priority"),
                  "unbound":a.get_editor_property("unbound"),"enabled":a.get_editor_property("enabled")}
            for key in ("auto_exposure_min_brightness","auto_exposure_max_brightness","auto_exposure_bias","white_temp"):
                if pp.get_editor_property("override_"+key):
                    vals[key]=pp.get_editor_property(key)
            volumes.append(vals)
    return {"lights":sorted(lights,key=lambda row:row["actor"]),"volumes":sorted(volumes,key=lambda row:row["actor"])}


class MaterialCapture:
    def __init__(self, job):
        self.job = job
        self.folder = Path(job["folder"])
        self.assets = unreal.EditorAssetLibrary
        self.editor = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
        self.world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
        self.temp = "/Game/__SurfaceStudioReview/J" + job["job"]
        self.owns_temp = False
        self.actors = []
        self.meshes = []
        self.target = self.handle = None
        self.report = {"level": self.world.get_path_name(), "mode":job["mode"], "size":job["size"],
                       "exposureEV":job["exposure"], "frames":[]}

    def spawn(self, cls, position, rotation):
        obj = self.editor.spawn_actor_from_class(cls,position,rotation,transient=True)
        if obj is None:
            raise RuntimeError("Could not create transient material review actor")
        self.actors.append(obj)
        return obj

    def begin(self):
        w,h = self.job["size"]
        if self.job["mode"] == "scene":
            name = self.job["camera"]
            candidates = [a for a in self.editor.get_all_level_actors() if isinstance(a,unreal.CameraActor)
                          and name in (a.get_actor_label(),a.get_path_name())]
            if len(candidates) != 1:
                raise ValueError("Choose one camera in the open level by unique label or full object path")
            actor = candidates[0]
            lens = actor.get_component_by_class(unreal.CameraComponent)
            pos,rot = actor.get_actor_location(),actor.get_actor_rotation()
            fov = lens.field_of_view
            self.report.update(camera=actor.get_path_name(), fov=fov, positionCm=[pos.x,pos.y,pos.z],
                               rotationDegrees=[rot.roll,rot.pitch,rot.yaw], aspect=lens.aspect_ratio,
                               lighting=scene_lighting(self.editor.get_all_level_actors()))
            self.jobs = [("scene", None)]
        else:
            self.import_swatches()
            self.center = unreal.Vector(713000.,-707000.,805000.)
            pos,rot = self.center+unreal.Vector(-160.,0.,0.),unreal.Rotator()
            mm = self.job["mm"]
            fov = math.degrees(2*math.atan((50*mm[0]/max(mm))/160.))
            self.swatch = self.spawn(unreal.StaticMeshActor,self.center,rot).static_mesh_component
            self.swatch.set_editor_property("mobility",unreal.ComponentMobility.MOVABLE)
            self.swatch.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
            self.swatch.set_editor_property("visible_in_scene_capture_only",True)
            self.swatch.set_cast_shadow(False)
            used = set()
            for actor in self.editor.get_all_level_actors():
                if isinstance(actor,unreal.DirectionalLight):
                    component = actor.get_component_by_class(unreal.DirectionalLightComponent)
                    slots = component.get_editor_property("lighting_channels")
                    used.update(i for i in range(3) if slots.get_editor_property("channel"+str(i)))
            channel = next((i for i in (2,1,0) if i not in used),2)
            flags = [i==channel for i in range(3)]
            self.swatch.set_lighting_channels(*flags)
            self.light_actor = self.spawn(unreal.RectLight,pos,rot)
            self.light = self.light_actor.get_component_by_class(unreal.RectLightComponent)
            self.light.set_editor_property("mobility",unreal.ComponentMobility.MOVABLE)
            self.light.set_editor_property("intensity_units",unreal.LightUnits.LUMENS)
            self.light.set_attenuation_radius(450.)
            self.light.set_source_width(56.)
            self.light.set_source_height(28.)
            self.light.set_lighting_channels(*flags)
            self.light.set_cast_shadows(False)
            self.report.update(fov=fov, channel=channel, sharedDirectionalChannel=channel in used,
                               lighting={"neutral":{"offsetCm":[-125,-23,28],"lumens":1100.},
                                         "side":{"offsetCm":[-43,-110,29],"lumens":1700.}})
            self.jobs = [(light,i) for light in ("neutral","side") for i in range(len(self.meshes))]
        camera = self.spawn(unreal.SceneCapture2D,pos,rot)
        self.component = camera.get_component_by_class(unreal.SceneCaptureComponent2D)
        self.target = unreal.RenderingLibrary.create_render_target2d(self.world,w,h,unreal.TextureRenderTargetFormat.RTF_RGBA8_SRGB)
        self.component.set_editor_property("texture_target",self.target)
        self.component.set_editor_property("capture_source",unreal.SceneCaptureSource.SCS_FINAL_COLOR_LDR)
        self.component.set_editor_property("fov_angle",fov)
        self.component.set_editor_property("always_persist_rendering_state",True)
        self.component.set_editor_property("capture_every_frame",False)
        cfg = unreal.PostProcessSettings()
        if self.job["mode"] == "lab":
            self.component.set_editor_property("primitive_render_mode",unreal.SceneCapturePrimitiveRenderMode.PRM_USE_SHOW_ONLY_LIST)
            self.component.show_only_actor_components(self.actors[0])
            self.component.set_editor_property("show_flag_settings",[
                unreal.EngineShowFlagsSetting(show_flag_name=n,enabled=False)
                for n in ("Atmosphere","Fog","SkyLighting","GlobalIllumination","Bloom","MotionBlur","Vignette")])
            cfg.set_editor_property("override_dynamic_global_illumination_method",True)
            cfg.set_editor_property("dynamic_global_illumination_method",unreal.DynamicGlobalIlluminationMethod.NONE)
            cfg.set_editor_property("override_reflection_method",True)
            cfg.set_editor_property("reflection_method",unreal.ReflectionMethod.NONE)
        else:
            cfg = lens.get_editor_property("post_process_settings")
            self.component.set_editor_property("projection_type",lens.get_editor_property("projection_mode"))
            self.component.set_editor_property("ortho_width",lens.get_editor_property("ortho_width"))
            self.component.set_editor_property("use_ray_tracing_if_enabled",True)
            if not cfg.get_editor_property("override_dynamic_global_illumination_method") and unreal.SystemLibrary.get_console_variable_int_value("r.DynamicGlobalIlluminationMethod")==1:
                cfg.set_editor_property("override_dynamic_global_illumination_method",True)
                cfg.set_editor_property("dynamic_global_illumination_method",unreal.DynamicGlobalIlluminationMethod.LUMEN)
            if not cfg.get_editor_property("override_reflection_method") and unreal.SystemLibrary.get_console_variable_int_value("r.ReflectionMethod")==1:
                cfg.set_editor_property("override_reflection_method",True)
                cfg.set_editor_property("reflection_method",unreal.ReflectionMethod.LUMEN)
        if self.job["exposure"] is not None:
            for key,value in (("auto_exposure_method",unreal.AutoExposureMethod.AEM_HISTOGRAM),
                              ("auto_exposure_min_brightness",self.job["exposure"]),
                              ("auto_exposure_max_brightness",self.job["exposure"]),("auto_exposure_bias",0.)):
                cfg.set_editor_property("override_"+key,True)
                cfg.set_editor_property(key,value)
        self.component.set_editor_property("post_process_settings",cfg)
        self.component.set_editor_property("post_process_blend_weight",1. if self.job["mode"]=="lab" or self.job["exposure"] is not None
                                           else lens.get_editor_property("post_process_blend_weight"))
        self.index = -1
        self.started = time.monotonic()
        self.advance()
        self.handle = unreal.register_slate_post_tick_callback(self.tick)

    def import_swatches(self):
        if self.assets.does_directory_exist(self.temp):
            raise RuntimeError("Material sample import directory is already occupied")
        self.owns_temp = True
        tasks = []
        for i in range(len(self.job["trials"])):
            task = unreal.AssetImportTask()
            for k,v in {"filename":str(self.folder/f"Swatch{i}.glb"),"destination_path":self.temp,
                        "automated":True,"save":False,"replace_existing":False}.items():
                task.set_editor_property(k,v)
            tasks.append(task)
        unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks(tasks)
        for task in tasks:
            meshes = [obj for obj in task.get_objects() if isinstance(obj,unreal.StaticMesh)]
            if len(meshes)!=1 or not meshes[0].get_material(0) or not meshes[0].get_material(0).get_path_name().startswith(self.temp+"/"):
                raise RuntimeError("The UE glTF importer did not produce a mesh with the supplied PBR material")
            self.meshes.append(meshes[0])
        if hasattr(unreal.AutomationLibrary,"finish_loading_before_screenshot"):
            unreal.AutomationLibrary.finish_loading_before_screenshot()

    def advance(self):
        self.index += 1
        if self.index >= len(self.jobs):
            self.finish()
            return
        mode, index = self.jobs[self.index]
        if index is not None:
            props = self.report["lighting"][mode]
            offset = unreal.Vector(*props["offsetCm"])
            self.light_actor.set_actor_location_and_rotation(self.center+offset,unreal.MathLibrary.make_rot_from_x(-offset),False,True)
            self.light.set_intensity(props["lumens"])
            self.swatch.set_static_mesh(self.meshes[index])
            self.swatch.set_material(0,self.meshes[index].get_material(0))
        self.ticks = 0
        self.changed = time.monotonic()
        self.component.capture_scene()

    def material_ready(self, index):
        # These five colour bars travel through the actual imported PBR material. Detect
        # unfinished shaders, a stale previous trial or an inverted/mirrored texture.
        width = self.job["size"][0]
        high = ((0,), (1,), (2,), (0,2), (0,1))
        for j in range(5):
            color = unreal.RenderingLibrary.read_render_target_pixel(self.world,self.target,int((j+.5)*width/5),
                                                                     self.job["strip"]//2)
            rgb = (color.r,color.g,color.b)
            expected = high[(index+j)%5]
            if min(rgb[k] for k in expected) <= max(rgb[k] for k in range(3) if k not in expected)+10:
                return False
        return True

    def tick(self, delta):
        try:
            if not self.folder.is_dir() or time.monotonic()-self.started > 100:
                self.finish("Material review expired")
                return
            self.ticks += 1
            if self.ticks == 2 and self.job["mode"]=="lab" and hasattr(unreal.AutomationLibrary,"finish_loading_before_screenshot"):
                unreal.AutomationLibrary.finish_loading_before_screenshot()
                self.changed = time.monotonic()
            # A background or minimized editor does not drive realtime viewport captures.
            self.component.capture_scene()
            needed = 24 if self.job["mode"]=="scene" else 6
            if self.ticks < needed and time.monotonic()-self.changed < 2.:
                return
            mode,i = self.jobs[self.index]
            if i is not None and not self.material_ready(i):
                if time.monotonic()-self.changed>30:
                    unreal.RenderingLibrary.export_render_target(self.world,self.target,str(self.folder),"failed.png")
                    raise RuntimeError("UE did not render the expected PBR colour markers for "+str(i))
                return
            leaf = mode+(str(i) if i is not None else "")+".png"
            unreal.RenderingLibrary.export_render_target(self.world,self.target,str(self.folder),leaf)
            if not (self.folder/leaf).is_file():
                raise RuntimeError("Unreal failed to write material review frame: "+leaf)
            self.report["frames"].append(leaf)
            self.advance()
        except Exception:
            self.finish(traceback.format_exc())

    def finish(self, error=None):
        failures = []
        if self.handle is not None:
            unreal.unregister_slate_post_tick_callback(self.handle)
            self.handle = None
        for actor in reversed(self.actors):
            try:
                if unreal.SystemLibrary.is_valid(actor):
                    self.editor.destroy_actor(actor)
            except Exception as exc:
                failures.append(str(exc))
        if self.target:
            unreal.RenderingLibrary.release_render_target2d(self.target)
        self.meshes.clear()
        if self.owns_temp and self.assets.does_directory_exist(self.temp):
            try:
                if not self.assets.delete_directory(self.temp):
                    failures.append("Could not remove temporary UE materials at "+self.temp)
            except Exception as exc:
                failures.append(str(exc))
        builtins.surface_material_jobs.pop(self.job["job"],None)
        if self.folder.is_dir():
            self.report.update(ok=not(error or failures),error=str(error or "; ".join(failures)))
            tmp = self.folder/"result.partial"
            tmp.write_text(json.dumps(self.report,ensure_ascii=False),"utf8")
            tmp.replace(self.folder/"result.json")


if not hasattr(builtins,"surface_material_jobs"):
    builtins.surface_material_jobs = {}
capture = MaterialCapture(JOB)
builtins.surface_material_jobs[JOB["job"]] = capture
try:
    capture.begin()
except Exception:
    capture.finish(traceback.format_exc())
result = {"job":JOB["job"]}

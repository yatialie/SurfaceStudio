"""Shared tool contract for desktop model runs, MCP clients and external agents."""
import hashlib
from io import BytesIO
import json
import os
import re
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np
from filelock import FileLock
from PIL import Image

from . import asset
from .agent_geometry import fit_sphere, geometry_sample, nearest_surface, profile, station_values, trace_band
from .landmark_plan import check_contract, classify_core, compare_arm, extent_options
from .distal import distal_reach
from .export import export_model
from .language import OPS, chart, execute
from .material import bake, ink_area_by_face, normalize_image, pen_image
from .model import SurfaceError, require
from .topology import Patch
from .prop_geometry import facts, facing_region, index_record, region
from .prop_uv import auto_atlas
from .edge_course import course
from .prop_material import bake_prop
from .industrial import FAMILIES, TEXTURES, bake_finishes
from .panel import panel_print, print_evidence
from .texture_source import CHANNELS,build_source,source_summary
from .weathering import EFFECTS,DISTRIBUTIONS,bake_stack,layer,layer_args,verify_stack,dried_deposit,wipe_pass


def obj(properties,required=()):
    return {"type":"object","properties":properties,"required":list(required),"additionalProperties":False}


STR={"type":"string"}
INT={"type":"integer"}
NUM={"type":"number"}
VEC={"type":"array","items":NUM}
GUIDE={"type":"array","items":VEC}
MEASURE={"component":INT,"axis":VEC,"region":STR}
TOOLS={}


def tool(name,description,props,required=()):
    TOOLS[name]={"name":name,"description":description,"inputSchema":obj(props,required)}


tool("inspect_mesh","Read actual geometry and anonymous connected-component bounds. -1 means whole mesh in other tools.",
     {"offset":INT,"limit":INT})
tool("measure_sections","Measure sections of the specified component at explicit signed distances along a normalized axis.",
     {**MEASURE,"stations":VEC},("component","axis","stations"))
tool("sample_geometry","Area-weighted, repeatable geometry samples and centroid for a candidate component. "
     "Use this for coarse shape evidence instead of enumerating individual faces.",
     {"component":INT,"count":INT,"seed":INT},("component","count"))
tool("fit_sphere","Fit a sphere to an axial interval of a component. Returns center, radius, residual and conditioning. "
     "A rounded proximal cap inside garments can suggest a pivot; a body-contact edge is a different observation.",
     {**MEASURE,"interval":VEC},("component","axis","interval"))
tool("run_surface","Execute a Surface 1 program. model is the full mesh; selection is the active GUI selection. "
     "Use emit for observations, record for persistent edits. Use language_reference for operation signatures.",
     {"source":STR},("source",))
tool("language_reference","List the language operators, types and examples.",{})
tool("mark_landmark","Record the model's semantic hypothesis, evidence and uncertainty; resolve a separate nearest surface address.",
     {"name":STR,"component":INT,"region":STR,"position":VEC,"uncertainty":NUM,"evidence":STR},
     ("name","component","position","uncertainty","evidence"))
tool("trace_band","Compute a full turn along continuous station limits on a model-selected surface. support is a broader "
     "interval of triangle centers supplying a cylinder chart. With guide, stations are arclength from its first point. "
     "For a design ending before an uncertain anatomical boundary, pass terminal_landmark: the upper limit must "
     "stay proximal to that estimate by its recorded uncertainty or explicit clearance. Returns original face addresses.",
     {**MEASURE,"name":STR,"support":VEC,"limits":VEC,"outward":VEC,"turns":INT,"guide":GUIDE,"evidence":STR,
      "terminal_landmark":STR,"clearance":NUM},
     ("name","component","axis","support","limits","outward","turns","evidence"))
tool("compare_arm_references","Given your shoulder hypothesis and actual fingertip (not wrist/cuff), compare joint "
     "stations from three independent labelled reference characters. Reports all scenarios, a robust interval, "
     "crossing-triangle risk, and a suggested shoulder-to-elbow painting span. For an arm inside a connected mesh "
     "you can supply a face-set record as region. A bent arm needs a centerline guide through shoulder to fingertip.",
     {**MEASURE,"name":STR,"shoulder":STR,"tip":VEC,"tip_uncertainty":NUM,"guide":GUIDE,
      "tip_policy":{"type":"string","enum":["bilateral_if_supported","provided"]},"tip_evidence":STR,
      "minimum_coverage":NUM,"envelope":{"type":"string","enum":["central","all_examples"]},"evidence":STR},
     ("name","component","axis","shoulder","tip","evidence"))
tool("inspect_hand_reach","Sweep a straight distal corridor across all mesh components at several radii. Compare the "
     "observed hand endpoint against bilateral reflected geometry when the limb has a matching counterpart. "
     "Returns geometric candidates, not an anatomical label. Especially useful for disconnected fingers and equipment.",
     {**MEASURE,"shoulder":STR,"tip":VEC,"tip_uncertainty":NUM},("component","axis","shoulder","tip"))
tool("trace_from_plan","Trace one full winding under a declared arm plan. Checks both start proximity and distal "
     "uncertainty, minimum axial coverage and the original triangles carrying the path. The default limits follow "
     "the measured shoulder, even under overlapping clothes. For a disk with two exactly coincident longitudinal lips, "
     "open_seam=true permits a continuous open spiral between lips without welding or crossing any unconnected edges. "
     "Allow reverse_allowed for either winding direction. Set maximize_extent=true to choose the widest tested "
     "shoulder-to-elbow interval that actually passes the surface and joint-cell checks. Explicit limits stay fixed.",
     {"name":STR,"plan":STR,"outward":VEC,"turns":INT,"limits":VEC,"support":VEC,"evidence":STR,
      "open_seam":{"type":"boolean"},"reverse_allowed":{"type":"boolean"},"terminal_landmark":STR,"clearance":NUM,
      "maximize_extent":{"type":"boolean"}},
     ("name","plan","outward","turns","evidence"))
tool("request_art","Describe a raster artwork needed from the host model's image generator. Register its returned PNG or "
     "create original pen artwork using draw_brush before applying it.",{"brief":STR},("brief",))
tool("draw_brush","Draw original transparent RGBA artwork from model-authored normalized 2D pen strokes; colors are CSS hex. "
     "Each stroke has points and a color, plus fill or width. Width is a fraction of image height.",
     {"name":STR,"width":INT,"height":INT,"strokes":{"type":"array","items":obj(
         {"points":GUIDE,"color":STR,"fill":{"type":"boolean"},"width":NUM},("points","color"))}},
     ("name","width","height","strokes"))
tool("attach_art","Register a PNG produced by the host image model under its generated_images folder or the session inbox.",
     {"path":STR,"description":STR},("path","description"))
tool("paint_surface","Apply a registered image on a completed winding. Physically restrict all drawn texels to its station "
     "limits. Build sRGB albedo, packed roughness/metallic and optional relief normal.",{
         "name":STR,"winding":STR,"art":STR,"size":INT,"width_fraction":NUM,"base":STR,"metal":NUM,
         "roughness":NUM,"ink_metal":NUM,"ink_roughness":NUM,"relief":NUM,"base_region":STR},
     ("name","winding","art","size","width_fraction","base","metal","roughness","ink_metal","ink_roughness"))
tool("export_glb","Export the full static mesh or just the requested painted chart with embedded textures in metres.",
     {"name":STR,"paint":STR,"only_chart":{"type":"boolean"}},("name","paint"))
tool("verify_paint","Check visible paint across its full width in physical surface units; optionally measure overlap "
     "with a recorded face set. This measures placement, not the correctness of a semantic label.",
     {"paint":STR,"region":STR},("paint",))
tool("view_material","Return an actual image of the selected material map to a vision-capable model for inspection.",
     {"paint":STR,"map":{"type":"string","enum":["albedo","metalRough","normal","mask","artwork"]},"size":INT},
     ("paint","map"))
tool("finish","Give the user a grounded result or a specific question if the evidence is ambiguous.",
     {"message":STR,"status":{"type":"string","enum":["completed","partial","needs_input"]}},("message","status"))

IDENTIFIERS={"type":"array","items":INT}
tool("plan_prop_output","Set the intended deliverable for this turn before authoring. A decorated job can deliver a verified base-only GLB as partial when a physical course fails.",
     {"product":{"type":"string","enum":["base","decorated","weathered","analysis"]}},("product",))
tool("inspect_prop","Read anonymous original connected pieces or smooth facets sorted by physical area. "
     "An optional component filters the page. Bounds and normals are in source coordinates. A row is evidence, not a part label.",
     {"kind":{"type":"string","enum":["component","facet"]},"component":INT,"offset":INT,"limit":INT},("kind",))
tool("bind_prop_part","Record a semantic instance from your geometry analysis. Combine arbitrary native components or facets. "
     "Use a separate name for each instance and attach observed geometric evidence.",
     {"name":STR,"role":STR,"basis":{"type":"string","enum":["component","facet"]},"ids":IDENTIFIERS,"evidence":STR,"parent":STR,"export_node":{"type":"boolean"}},
     ("name","role","basis","ids","evidence"))
tool("select_facing","Record the outer facing surface of a named part by direction, physical depth and normal angle. "
     "Use for individual face veneers or paint. Directions are in the current model coordinates.",
     {"name":STR,"part":STR,"direction":VEC,"depth_mm":NUM,"max_angle":NUM},("name","part","direction","depth_mm","max_angle"))
tool("trace_prop_edge","On a selected part, trace from the top surface across an actual beveled edge to the front face. "
     "up and front point outwards. across from 0 to 1 moves along cross(up,front), toward the right. All distances in mm. "
     "The two edges of the whole strip must follow the same profile. For a selected assembly with a physically abutting removable lip, "
     "set contact=true to verify two distinct collinear native edge chains over the entire width; no vertex is welded.",
     {"name":STR,"part":STR,"up":VEC,"front":VEC,"across":NUM,"width_mm":NUM,"top_mm":NUM,"front_mm":NUM,"contact":{"type":"boolean"}},
     ("name","part","up","front","across","width_mm","top_mm","front_mm"))
tool("unwrap_prop","Create a pose-invariant intrinsic atlas. For a physical course, reserve texels in its locally cut arc-length chart. "
     "Alternatively supply priority_region for a measured label area or another named surface island selection. target_size is the intended runtime mip size, feature_mm the finest feature, min_texels its desired width there. Read sampling.budgetMet and attainedTexels.",
     {"name":STR,"resolution":INT,"gutter":INT,"course":STR,"priority_region":STR,"boost":NUM,"target_size":INT,"feature_mm":NUM,"min_texels":NUM},("name","resolution","gutter"))
tool("paint_prop","Bake the complete prop in physical coordinates into a base color, metallic-roughness and tangent-normal atlas. "
     "Unassigned pieces receive wood, elongated along each board. Choose per-instance materials for hardware or other parts. "
     "Draw a repeatable decorative pen tile with draw_brush first. Two narrow continuous inlay rails frame its alpha design.",
     {"name":STR,"atlas":STR,"course":STR,"art":STR,"wood":STR,"brass":STR,"inlay":STR,"repeat_mm":NUM,"roughness":NUM,
      "layers":{"type":"array","items":obj({"part":STR,"material":{"type":"string","enum":["wood","brass","iron","lacquer"]},
                                           "grain":VEC},("part","material"))}},
     ("name","atlas","course","art","wood","brass","inlay","repeat_mm","roughness","layers"))
tool("verify_prop","Read physical top/bevel/front ink coverage and verify the saved part, course and atlas references for this complete material.",
     {"paint":STR},("paint",))
tool("paint_prop_base","Bake the complete independent base PBR now, even when decoration cannot be traced. Supply wood, brass, wood roughness, up and front, plus per-part material/wood-grain layers. It needs no artwork or course. Verify and export this layer when detail is unavailable.",
     {**{k:TOOLS["paint_prop"]["inputSchema"]["properties"][k] for k in ("name","atlas","wood","brass","roughness","layers")},
      "up":VEC,"front":VEC},("name","atlas","wood","brass","roughness","layers","up","front"))
tool("decorate_prop","Apply artwork using an existing verified base material's stored board axes, palette and layers. Re-evaluate the base in physical space on the detail atlas.",
     {"name":STR,"base":STR,"atlas":STR,"course":STR,"art":STR,"inlay":STR,"repeat_mm":NUM},
     ("name","base","atlas","course","art","inlay","repeat_mm"))
tool("place_panel_print","Fit and validate a physically sized rectangular print on an outward-facing planar sheet of a named part. "
     "outward and vertical are unit directions, placement is [horizontal,vertical] from 0 to 1 within its planar facet bounds. "
     "Requires full footprint coverage and visibility from outside. Then pass this record to unwrap_prop as course.",
     {"name":STR,"part":STR,"outward":VEC,"vertical":VEC,"placement":VEC,"width_mm":NUM,"height_mm":NUM},
     ("name","part","outward","vertical","placement","width_mm","height_mm"))
FINISH_FIELDS={"name":STR,"family":{"type":"string","enum":list(FAMILIES)},"color":STR,"roughness":NUM,
               "texture":{"type":"string","enum":list(TEXTURES)},"scale_mm":NUM,"relief_mm":NUM,"axis":VEC}
tool("bake_hard_surface","Bake a whole manufactured prop. Define a named finish palette, explicitly choose default finish and per-part bindings. "
     "Bare metal is metallic; coating (including painted steel), polymer and rubber are dielectric. Scale and relief are mm. "
     "Choose a brush axis for directional scratches and roughness; smooth materials can use any nonzero axis, relief 0. "
     "Optional panel is a place_panel_print record and art is the ID returned by draw_brush. Without them this produces base PBR.",
     {"name":STR,"atlas":STR,"finishes":{"type":"array","items":obj(FINISH_FIELDS,tuple(FINISH_FIELDS))},
      "default":STR,"layers":{"type":"array","items":obj({"part":STR,"material":STR},("part","material"))},
      "up":VEC,"front":VEC,"panel":STR,"art":STR,"ink_roughness":NUM},("name","atlas","finishes","default","layers","up","front"))


tool("generate_texture_source","Generate an original bitmap on the connected image backend, using the signed-in local Codex by default for external MCP. execution=host returns a ticket to fulfill using the host's own image generator and register_texture_source. Width is the real-world tile width in mm.",
     {"name":STR,"brief":STR,"role":{"type":"string","enum":["albedo","coverage"]},"width_mm":NUM,
      "execution":{"type":"string","enum":["connected","host"]}},("name","brief","role","width_mm"))
tool("register_texture_source","Register aligned images by their art IDs in the current editable project. Combine albedo, white-is-present coverage, roughness, metallic or scalar height. Optional job completes an external image-generation ticket.",
     {"name":STR,"maps":obj({k:STR for k in sorted(CHANNELS)}),"width_mm":NUM,"job":STR,"height_range_mm":VEC,
      "coverage_from":{"type":"string","enum":["luminance","inverted","alpha"]}},("name","maps","width_mm"))
tool("texture_catalog","Read embedded texture sources, available art and generation ticket status.",{})
tool("view_texture_source","Inspect the real embedded image before assigning it to weathering or a finish.",
     {"source":STR,"channel":STR,"size":INT},("source","channel"))

STRINGS={"type":"array","items":STR}
from .overlay_art import STYLES as BITMAP_STYLES
_projection=obj({"originMm":VEC,"uAxis":VEC,"vAxis":VEC,"sizeMm":VEC,"depthMm":NUM},("originMm","uAxis","vAxis"))
tool("generate_pbr_overlay","Generate real reusable PNG layers (pigment, opacity, roughness, physical height and coat) locally. Negative depth_mm carves the surface. Engraving supports Unicode text.",
     {"name":STR,"kind":{"type":"string","enum":list(BITMAP_STYLES)},"size_mm":VEC,"pixels":INT,"seed":INT,
      "text":STR,"depth_mm":NUM,"tint":STR},("name","kind","size_mm"))
tool("place_pbr_overlay","Place an embedded bitmap material over named surfaces or *. Image U points right, V down; their reversed cross product points out of the material. Reuse the same material on multiple projecting planes. Bake via bake_material_stack.",
     {"name":STR,"source":STR,"targets":STRINGS,"placements":{"type":"array","items":_projection},
      "opacity":NUM,"blend":{"type":"string","enum":["normal","multiply"]},"height_gain":NUM},("name","source","targets","placements"))
LAYER_FIELDS={"effect":{"type":"string","enum":list(EFFECTS)},"targets":STRINGS,"distribution":{"type":"string","enum":list(DISTRIBUTIONS)},
    "refs":STRINGS,"source":STR,"color":STR,"opacity":NUM,"coverage":NUM,"period":NUM,"radius":NUM,"roughness":NUM,
    "metallic":NUM,"relief":NUM,"seed":INT,"finishes":STRINGS,"exclude":STRINGS,"protect_print":{"type":"boolean"},
    "enabled":{"type":"boolean"},"levels":VEC,"width_mm":NUM,"mapping":{"type":"string","enum":["triplanar","stamp","decal"]},"mask_from":STR,"edge_hardness":NUM,
    "projectors":{"type":"array","items":_projection},"blend":{"type":"string","enum":["normal","multiply"]},"height_gain":NUM,
    "sediment":{"type":"string","enum":["film","rim","grains"]},"rim_mm":NUM,"grain_mm":NUM,
    "grain_layout":{"type":"string","enum":["clustered","stratified"]},"sheen":NUM,"fiber_mm":NUM,"wipe_path":GUIDE}
tool("split_dried_deposit","Expand one sourced stain or mineral template into three named, independently tunable material layers: translucent film, capillary rim and clustered grains. The same stamp placement/seed is retained. Use returned names in order instead of the original single deposit.",
     {"template":STR,"prefix":STR,"rim_mm":NUM,"grain_mm":NUM},("template","prefix","rim_mm","grain_mm"))
tool("set_wipe_pass","Author one finite cloth stroke in normalized view-plane coordinates of the target surface, with physical width and fiber size in mm. Supply outward and vertical in model coordinates, and named earlier deposits/oils with different removable fractions. A shared stroke recomposes color, roughness, relief and metalness; sheen optionally polishes the exposed surface. Other layers retain their masks.",
     {"name":STR,"targets":STRINGS,"path":GUIDE,"normal":VEC,"up":VEC,"width_mm":NUM,"pressure":NUM,"sheen":NUM,
      "fiber_mm":NUM,"seed":INT,"affects":{"type":"array","items":obj({"layer":STR,"fraction":NUM},("layer","fraction"))}},
     ("name","targets","path","normal","up","width_mm","pressure","sheen","fiber_mm","seed","affects"))
tool("inspect_material_project","Inspect reusable clean paints, named parts, finish names, embedded image sources, weather layers and baked stacks without returning face arrays.",{})
tool("set_material_layer","Author an editable physical material layer. targets, refs and exclude are named part records; "
     "beneath limits deposition to upward-facing surfaces below reference centers, near to a physical sphere, convex/recess to native edge bands, cavity to ray AO. "
     "period is the physical texture tile width (mm), radius is the placement influence in mm, relief is signed mm, width_mm is scratch width. "
     "metallic=-1 preserves substrate, chip normally reveals metallic=1 with negative relief, coffee/limescale use metallic=0 with positive relief, "
     "oil/polish usually lower roughness. finish uses an embedded photo albedo or aligned material-channel set. Source is optional for procedural damage. "
     "Set finishes to restrict clean finish names. mapping=stamp places one calibrated coverage image directly underneath each named reference without tiling. "
     "mask_from clips to an earlier layer mask. On chipped coatings use edge_hardness around 0.8–1 to distinguish a broken paint front from a rubbed fade. Preserve printed art by default.",
     {"name":STR,**LAYER_FIELDS},("name","effect","targets","distribution","color","opacity","coverage","roughness","metallic","relief","seed"))
tool("tune_material_layer","Revise only the supplied parameters of an existing material layer, then rebake from the clean material. Enable/disable layers and change their bake order without cumulative damage.",
     {"name":STR,**LAYER_FIELDS},("name",))
tool("bake_material_stack","Compose layers in the supplied bottom-to-top order over the named clean original PBR. "
     "Bakes coordinated color, roughness, metalness, normals, signed height, per-layer masks and actual finite-radius AO. "
     "AO radius and probe spacing are mm; choose 24 or 32 ray directions. A zero radius disables AO.",
     {"name":STR,"base":STR,"layers":STRINGS,"ao_radius_mm":NUM,"ao_spacing_mm":NUM,"ao_directions":INT},("name","base","layers"))
_stock={"stock":STR,"axis":VEC,"originMm":VEC,"widthMm":NUM,"lengthMm":NUM,"phase":VEC,"weather":NUM}
_segments=obj({"axis":VEC,"cutsMm":VEC,"profiles":{"type":"array","items":obj(_stock,("axis","originMm"))}},("axis","cutsMm","profiles"))
_piece=obj({**_stock,"part":STR,"sections":_segments},("axis","originMm","part"))
_registration_axis=obj({"ref":STR,"at":STR,"offsetMm":NUM,"name":STR,"id":INT,"face":INT,"weights":VEC})
_letter=obj({"text":STR,"font":{"type":"string","enum":["sans","bold","serif","mono"]},"xMm":NUM,"topMm":NUM,
             "sizeMm":NUM,"strokeMm":NUM,"align":STR,"color":STR},("text","xMm","topMm","sizeMm"))
_print=obj({"name":STR,"part":STR,"mode":{"type":"string","enum":["plane","cylinder"]},"up":VEC,"front":VEC,"outward":VEC,
            "sizeMm":VEC,"placement":VEC,"registration":obj({"x":_registration_axis,"y":_registration_axis}),
            "originMm":VEC,"bottomMm":NUM,"heightMm":NUM,"radiusMm":NUM,"radiusToleranceMm":NUM,"seamDegrees":NUM,"protectMm":GUIDE,
            "artSource":STR,"fill":STR,"text":{"type":"array","items":_letter},"inkRoughness":NUM},("name","part","mode","up"))
_print_recipe=obj({"resolution":INT,"targetSize":INT,"masterPixelsPerMm":NUM,"minTexels":NUM,"featureMm":NUM,"gutter":INT,
                   "protect":{"type":"boolean"},"minTextIoU":NUM,"maxColorMAE":NUM,"maxInkColorMAE":NUM,"maxSeamError":NUM,
                   "default":STR,"finishes":{"type":"array","items":obj(FINISH_FIELDS,tuple(FINISH_FIELDS))},
                   "bindings":{"type":"array","items":obj({"part":STR,"material":STR},("part","material"))},
                   "prints":{"type":"array","items":_print}},("prints",))
tool("bake_registered_print","Typeset exact Unicode text in mm on exposed planes or around a cylinder. Plane registration aligns frame edges to bounds, original edges, surface points or a named part. Cylinder originMm, radiusMm, up/front, bottomMm and heightMm define a 360 degree master. Its middle faces front. Protect print boxes and select a clear meridian; text xMm/topMm use the master top left.",{"name":STR,"recipe":_print_recipe},("name","recipe"))
tool("inspect_print_mips","Measure physical print coverage, ink shape, base colour and smooth seam errors at multiple mip sizes.",{"paint":STR,"levels":IDENTIFIERS},("paint",))
from .timber_layers import CONTROLS as WOOD_CONTROLS, MAP_ROLES as WOOD_MAP_ROLES
_wood_layers={s:obj({**{k:(INT if k=="seed" else NUM) for k in controls},
                     **{key:STR for layer,key in WOOD_MAP_ROLES if s==layer},
                     **({"tint":STR} if s=="color" else {})}) for s,controls in WOOD_CONTROLS.items()}
tool("bake_solid_timber","Bake named physical timber pieces in mm, with optional planar joints. Use * for the whole model. "
     "Set pbrLayers to {} or specify independent color, pores, surface and coat controls to generate layered wood. "
     "The optional source supplies pigment only; pores.map reads height, surface.map and coat.map read roughness, coat.coverage reads coverage. "
     "Omit base to create a neutral substrate and atlas; phase is in scan repeats.",
     {"name":STR,"base":STR,"source":STR,"heightSource":STR,"chart":STR,"resolution":INT,"pieces":{"type":"array","items":_piece},"pbrLayers":obj(_wood_layers),
      "precision":obj({"defaultTier":INT,"rates":IDENTIFIERS,"maxSize":INT,"gutter":INT,
                       **{k:{"type":"object","additionalProperties":INT} for k in ("groups","regions","components")}})},("name","pieces"))
tool("inspect_timber_seams","Compare filtered UV borders in common object space. Return statistics and the worst edges at the selected mip.",
     {"paint":STR,"bindings_from":STR,"mip":INT},("paint",))
tool("preview_material_object","Look at the full 3D model under studio lighting, a PBR data channel or a named layer mask projected onto the object. "
     "eye is the direction from object toward camera, up a nonparallel image-up vector. Optional region frames a close-up, compare_to adds a clean before view.",
     {"paint":STR,"eye":VEC,"up":VEC,"size":INT,"region":STR,"compare_to":STR,"layer":STR,
      "mode":{"type":"string","enum":["pbr","albedo","roughness","metallic","normal","ao","wear","layer","clearcoat","coatRoughness"]}},("paint","eye","up"))
tool("compare_reference","At any production stage, render the current or a saved session revision beside a reference, over it, "
     "or as colored silhouettes. Use the art ID from texture_catalog/add_image/attach_art. Omit paint for clay. "
     "Choose arbitrary eye/up directions, orthographic or perspective, lighting, a named region, zoom and canvas offset. "
     "Set camera_position in model units for a calibrated perspective camera; eye points backward along the view axis. "
     "Positive offset moves right/down in fractions of the canvas. Crop is normalized [left,top,right,bottom]. "
     "Silhouette metrics require foreground alpha and measure only the alignment of the two outlines.",
     {"reference":STR,"paint":STR,"region":STR,"revision":INT,"eye":VEC,"up":VEC,"size":INT,
      "layout":{"type":"string","enum":["side_by_side","overlay","silhouette"]},
      "surface":{"type":"string","enum":["clay","pbr","albedo","roughness","metallic","normal","ao"]},
      "projection":{"type":"string","enum":["orthographic","perspective"]},"camera_position":VEC,"fov":NUM,"zoom":NUM,"offset":VEC,
      "crop":VEC,"opacity":NUM,"lighting":{"type":"string","enum":["studio","neutral","side"]},
      "isolate":{"type":"boolean"}},("reference",))
tool("check_model_export","Check the geometry and selected PBR maps before exporting. Returns problems, warnings and the "
     "normal/tangent data a GLB will carry without writing a file. Omit paint to check a geometry-only export.",
     {"paint":STR,"chart":STR,"format":{"type":"string","enum":["glb","obj"]},
      "only_chart":{"type":"boolean"},"flat":{"type":"boolean"}})
tool("export_texture_set","Export a standalone ZIP with separate PBR channels, packed ORM, GL and DX normals, 16-bit signed additional relief, "
     "every enabled layer mask, hashes, physical units and editable layer manifest.",{"name":STR,"paint":STR},("name","paint"))


from . import sample_agent
sample_agent.register(tool,obj)


def atomic_json(path,data):
    fd,tmp=tempfile.mkstemp(dir=path.parent,suffix=".tmp")
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as out:
            json.dump(data,out,ensure_ascii=False,allow_nan=False,separators=(",",":"))
        os.replace(tmp,path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def short(value):
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,list):
        if len(value)>72:return {"count":len(value),"first":[short(x) for x in value[:12]]}
        return [short(v) for v in value]
    if isinstance(value,dict):return {k:short(v) for k,v in value.items() if not isinstance(v,bytes)}
    return value


def name_of(s):
    require(isinstance(s,str) and re.fullmatch(r"[\w-](?:[\w -]{0,70}[\w-])?",s) and
            s.upper() not in {"CON","PRN","AUX","NUL",*(f"COM{i}" for i in range(1,10)),*(f"LPT{i}" for i in range(1,10))},
            "Use a short name containing letters, digits, internal spaces, '-' or '_'")
    return s


def validate(value,schema,path):
    kind=schema["type"]
    if kind=="object":
        require(isinstance(value,dict),f"{path} must be an object")
        props=schema.get("properties",{})
        extra=schema.get("additionalProperties",False)
        require(set(schema.get("required",()))<=value.keys() and (isinstance(extra,dict) or value.keys()<=props.keys()),f"{path}: incorrect argument names")
        for k,v in value.items():validate(v,props.get(k,extra),f"{path}.{k}")
    elif kind=="array":
        require(isinstance(value,list),f"{path} must be a list")
        for i,v in enumerate(value):validate(v,schema["items"],f"{path}[{i}]")
    elif kind=="number":require(type(value) in (int,float) and np.isfinite(value),f"{path} must be finite")
    elif kind=="integer":require(type(value) is int,f"{path} must be an integer")
    elif kind=="boolean":require(type(value) is bool,f"{path} must be boolean")
    else:require(isinstance(value,str),f"{path} must be text")
    if "enum" in schema:require(value in schema["enum"],f"Invalid value for {path}")


class Session:
    def __init__(self,folder):
        self.folder=Path(folder).resolve()
        self.index=self.folder/"session.json"
        self.lock=FileLock(str(self.folder/".lock"),timeout=120)
        self.rev=None
        self.mesh=self.domain=None

    @classmethod
    def create(cls,mesh,folder,task,selection=None):
        session=cls(folder)
        session.folder.mkdir(exist_ok=True,parents=True)
        with session.lock:
            require(not session.index.exists(),"Agent session already exists")
            for sub in ("revisions","art","inbox","exports","events","requests"):
                (session.folder/sub).mkdir(exist_ok=True)
            asset.save(mesh,session.snapshot(0))
            selected=None
            if selection is not None and not selection.whole:
                np.save(session.folder/"selection.npy",selection.faces,allow_pickle=False)
                selected="selection.npy"
            session.write({"version":2,"eventCount":0,"id":uuid.uuid4().hex,"revision":0,"selection":selected,
                           "status":"active","task":task,"art":{},"messages":[{"role":"user","text":task}],
                           "events":[]})
        return session

    def header(self):
        return json.loads(self.index.read_text(encoding="utf-8"))

    def read(self,recent=None):
        state=self.header()
        if "eventCount" in state:
            n=state["eventCount"]
            start=0 if recent is None else max(0,n-recent)
            state["events"]=[json.loads((self.folder/"events"/f"{i:08}.json").read_text(encoding="utf-8"))
                             for i in range(start+1,n+1)]
        return state

    def write(self,state):
        if "eventCount" not in state:
            atomic_json(self.index,state)
            return
        count=state["eventCount"]
        for e in state["events"]:
            if e["step"]<=count:continue
            require(e["step"]==count+1,"Journal sequence mismatch")
            atomic_json(self.folder/"events"/f"{e['step']:08}.json",e)
            if e["requestId"]:
                ref=hashlib.sha256(e["requestId"].encode()).hexdigest()
                atomic_json(self.folder/"requests"/(ref+".json"),{"step":e["step"]})
            count=e["step"]
        atomic_json(self.index,{**{k:v for k,v in state.items() if k!="events"},"eventCount":count})

    def snapshot(self,revision):
        return self.folder/"revisions"/f"{revision:06}.surfasset"

    def load_mesh(self,state):
        revision=state["revision"]
        if self.rev!=revision:
            self.mesh=asset.load(self.snapshot(revision))
            self.domain=Patch(self.mesh)
            self.selection=(Patch(self.mesh,np.load(self.folder/"selection.npy",allow_pickle=False))
                            if state.get("selection") else self.domain)
            self.rev=revision
        return self.mesh

    def followup(self,message):
        require(isinstance(message,str) and message.strip(),"Empty task")
        with FileLock(str(self.folder/".model-run.lock"),timeout=0), self.lock:
            state=self.read(recent=1)
            state["task"]=message
            state["status"]="active"
            for field in ("propProduct","propExport","textureSet","outcome"):state.pop(field,None)
            state["messages"].append({"role":"user","text":message})
            self.write(state)

    def part(self,index):
        return self.domain if index==-1 else self.domain.component(index)

    def scope(self,args):
        part=self.part(args["component"])
        if not args.get("region"):return part
        value=self.mesh.records[args["region"]]["value"]
        require(isinstance(value,dict) and "faces" in value,"Expected a recorded face set")
        ids=np.asarray(value["faces"])
        require(ids.ndim==1 and ids.dtype.kind in "iu" and len(ids) and np.isin(ids,part.faces).all(),
                "Region lies outside the selected component")
        return Patch(self.mesh,ids)

    def add_file(self,path,description):
        return self.add_image_bytes(Path(path).read_bytes(),description,"host")

    def add_image_bytes(self,data,description,actor):
        raw=normalize_image(data)
        with self.lock:
            state=self.read(recent=1)
            item=self._add_art(state,raw,description)
            state["art"][item["art"]].setdefault("origin",actor)
            self.event(state,actor,"add_image",{"description":description},item,True)
            self.write(state)
            return item

    def _add_art(self,state,raw,description):
        sha=hashlib.sha256(raw).hexdigest()
        key=sha[:24]
        path=self.folder/"art"/f"{sha}.png"
        if not path.exists(): path.write_bytes(raw)
        state["art"][key]={"sha256":sha,"description":description}
        return {"art":key,**state["art"][key]}

    @staticmethod
    def event(state,actor,tool_name,args,result,ok,request_id=None):
        last=state["events"][-1]["step"] if state["events"] else state.get("eventCount",0)
        e={"step":last+1,"time":time.time(),"actor":actor,"tool":tool_name,
           "arguments":args,"ok":ok,"result":short(result),"revision":state["revision"],"requestId":request_id}
        state["events"].append(e)
        return e

    def call(self,tool_name,args,actor="external-agent",request_id=None):
        with self.lock:
            state=self.read(recent=1)
            if request_id:
                old=next((e for e in reversed(state["events"]) if e["requestId"]==request_id),None)
                if old is None and "eventCount" in state:
                    ref=hashlib.sha256(request_id.encode()).hexdigest()
                    pointer=self.folder/"requests"/(ref+".json")
                    if pointer.is_file():
                        step=json.loads(pointer.read_text(encoding="utf-8"))["step"]
                        if step<=state["eventCount"]:
                            entry=json.loads((self.folder/"events"/f"{step:08}.json").read_text(encoding="utf-8"))
                            if entry["requestId"]==request_id:old=entry
                if old:
                    require(old["tool"]==tool_name and old["arguments"]==args,"Request ID reused for a different call")
                    return old
            require(state["status"]=="active" or tool_name in ("compare_reference","check_model_export") or tool_name in sample_agent.READ_TOOLS,
                    "Start a follow-up before adding another action")
            mesh=self.load_mesh(state)
            old_records=mesh.records.copy()
            try:
                require(tool_name in TOOLS,f"Unknown agent tool {tool_name}")
                validate(args,TOOLS[tool_name]["inputSchema"],tool_name)
                result=self.dispatch(state,tool_name,args)
                changed=old_records.keys()!=mesh.records.keys() or any(mesh.records[k] is not v for k,v in old_records.items())
                if changed:
                    rev=state["revision"]+1
                    asset.save(mesh,self.snapshot(rev))
                    state["revision"]=self.rev=rev
                ok=True
            except (ValueError,TypeError,KeyError,IndexError,OSError,RuntimeError) as e:
                mesh.records=old_records
                result={"error":str(e)}
                ok=False
            event=self.event(state,actor,tool_name,args,result,ok,request_id)
            self.write(state)
            return event

    @staticmethod
    def proof_id(paint,intent):
        return hashlib.sha256(asset.canonical({"mask":hashlib.sha256(paint["mask"]).hexdigest(),
              "chart":paint["chartDigest"],"limits":intent["limits"],"plan":intent.get("planEvidence")})).hexdigest()

    @staticmethod
    def prop_export_identity(mesh,name):
        p=mesh.records[name]["value"]
        d=hashlib.sha256(asset.canonical([p["chartDigest"],p["bindings"],p.get("application","decorated")]))
        if p.get("application")=="weathered":d.update(asset.canonical([p["stackDigest"],p["aoSettings"],bool(p.get("mapOcclusion"))]))
        for role in ("albedo","metalRough","normal"):d.update(hashlib.sha256(p[role]).digest())
        for key,entry in sorted(mesh.records.items()):
            r=entry["value"]
            if isinstance(r,dict) and r.get("kind")=="surface-region/1" and r.get("role") and r.get("exportNode",True):
                d.update(asset.canonical([key,r["role"],r.get("nodeParent")]))
                d.update(np.asarray(r["faces"],dtype="<u4").tobytes())
        return d.hexdigest()

    @staticmethod
    def material_proof(mesh,p):
        at=mesh.records[p["chart"]]["value"]
        proof=[asset.chart_digest(at),asset.prop_binding_digest(mesh,p["course"],p["layers"],p.get("part")),
               hashlib.sha256(p.get("mask",p["albedo"])).hexdigest()]
        if "sampleRecipe" in p and p.get("application")=="base":
            from .export import validate_prop_paint
            validate_prop_paint(mesh,p)
            proof.extend([p["sampleInputsSHA256"],*[hashlib.sha256(p[k]).hexdigest() for k in ("albedo","metalRough","normal")]])
        elif p.get("application")=="weathered":
            proof.append(p["stackDigest"])
            proof.extend(hashlib.sha256(p[k]).hexdigest() for k in ("albedo","metalRough","normal","wearMask","relief"))
        elif "printRecipe" in p:
            from .export import validate_prop_paint
            validate_prop_paint(mesh,p)
            proof.extend([p["printDigest"],*[hashlib.sha256(p[k]).hexdigest() for k in ("albedo","metalRough","normal")]])
        elif "timberRecipe" in p:
            from .export import validate_prop_paint
            validate_prop_paint(mesh,p)
            proof.extend((p["timberInputsSHA256"],hashlib.sha256(p["albedo"]).hexdigest(),hashlib.sha256(p["normal"]).hexdigest()))
        if "clearcoat" in p:proof.append(hashlib.sha256(p["clearcoat"]).hexdigest())
        if "totalRelief" in p:proof.append(hashlib.sha256(p["totalRelief"]).hexdigest())
        return proof

    def dispatch(self,state,key,a):
        mesh=self.mesh
        original_arguments=a
        def record(name,value):
            mesh.records[name]={"source":json.dumps({"tool":key,"arguments":original_arguments},ensure_ascii=False,sort_keys=True),
                                "value":value}
        if key in sample_agent.TOOLS:
            return sample_agent.dispatch(self,state,key,a,record)
        if key=="generate_texture_source":
            from .texture_jobs import submit
            return submit(state,mesh,name_of(a["name"]),a["brief"],a["role"],a["width_mm"])
        if key=="texture_catalog":
            return {"sources":{k:source_summary(r["value"]) for k,r in mesh.records.items() if isinstance(r["value"],dict)
                               and r["value"].get("kind")=="texture-source/1"},"jobs":state.get("textureJobs",{}),"art":state["art"]}
        if key=="register_texture_source":
            name=name_of(a["name"]);job=a.get("job");spec=state.get("textureJobs",{}).get(job)
            if job:require(spec is not None and name==spec["name"] and a["width_mm"]==spec["widthMm"] and spec["role"] in a["maps"],"Mismatched material ticket")
            old=mesh.records.get(name,{}).get("value")
            require(old is None or isinstance(old,dict) and old.get("kind")=="texture-source/1","Name belongs to another record")
            maps={};origins={}
            for role,art_id in a["maps"].items():
                info=state["art"][art_id];maps[role]=(self.folder/"art"/(info["sha256"]+".png")).read_bytes()
                origins[role]={"origin":info.get("origin","registered art"),"description":info.get("description",""),"sha256":info["sha256"]}
            provenance={"inputs":origins}
            if "height_range_mm" in a:
                span=a["height_range_mm"]
                require("height" in maps and len(span)==2 and span[0]<=0<=span[1] and span[0]<span[1],"Height needs a signed physical black/white range")
                provenance["heightRangeMm"]=span
            if job:provenance.update(job=job,prompt=spec["prompt"])
            value=build_source(maps,a["width_mm"],provenance,a.get("coverage_from","luminance"))
            if spec and spec["status"]=="ready":
                require(spec.get("hashes")==value["mapHashes"],"A completed ticket already owns a different generated image")
            record(name,value)
            if job:spec.update(status="ready",source=name,hashes=value["mapHashes"])
            return {"source":name,**source_summary(value)}
        if key=="generate_pbr_overlay":
            from .overlay_art import generate
            name=name_of(a["name"]);require(name not in mesh.records and len(a["size_mm"])==2,"Choose a new source name and two physical dimensions")
            value=generate(a["kind"],*a["size_mm"],**{k:a[k] for k in ("pixels","seed","text","depth_mm","tint") if k in a})
            record(name,value);return {"source":name,**source_summary(value)}
        if key=="place_pbr_overlay":
            from .overlay import bitmap_layer,limits
            name=name_of(a["name"]);src=mesh.records.get(a["source"],{}).get("value",{})
            require(src.get("kind")=="texture-source/1","Unknown overlay bitmap source");limits(src)
            for n in a["targets"]:
                require(n=="*" or mesh.records.get(n,{}).get("value",{}).get("kind")=="surface-region/1","Unknown target "+n)
            previous=mesh.records.get(name,{}).get("value",{})
            require(not previous or previous.get("kind")=="material-layer/1","Choose a layer name")
            value=bitmap_layer(a["targets"],a["source"],a["placements"],**{k:a[k] for k in ("opacity","blend","height_gain") if k in a})
            record(name,value);return {"name":name,**value}
        if key=="view_texture_source":
            v=mesh.records[a["source"]]["value"]
            require(v.get("kind")=="texture-source/1" and a["channel"] in v["maps"],"Unknown source map")
            return self.preview(v["maps"][a["channel"]],a["channel"],a.get("size",512))
        if key=="plan_prop_output":
            if state.get("propProduct") not in ("decorated","weathered") or a["product"]=="weathered":state["propProduct"]=a["product"]
            return {"requestedProduct":state["propProduct"]}
        if key=="inspect_material_project":
            result={"paints":{},"regions":{},"sources":{},"layers":{},"samples":{}}
            for k,r in mesh.records.items():
                v=r["value"]
                if not isinstance(v,dict):continue
                if asset.is_paint(v):
                    result["paints"][k]={"application":v.get("application"),"chart":v.get("chart"),"base":v.get("basePaint"),
                        "order":v.get("stackLayers",[]),"finishes":[x["name"] for x in v.get("style",{}).get("finishes",[])]}
                    if "pbrLayers" in v.get("timberRecipe",{}):
                        result["paints"][k]["pbrLayers"]=v["timberRecipe"]["pbrLayers"]
                elif v.get("kind")=="surface-region/1":result["regions"][k]={"role":v.get("role"),"faces":len(v["faces"])}
                elif v.get("kind")=="texture-source/1":result["sources"][k]={"maps":list(v["maps"]),"widthMm":v["widthMm"],"size":v["size"]}
                elif v.get("kind")=="material-layer/1":result["layers"][k]=v
                elif v.get("kind")=="material-sample/1":
                    result["samples"][k]={p:v[p] for p in ("preset","sizeMm","size","params","evidence","digest")}
            return result
        if key=="split_dried_deposit":
            prefix=name_of(a["prefix"]);template=mesh.records[a["template"]]["value"]
            values=dried_deposit(template,a["rim_mm"],a["grain_mm"])
            names=[name_of(prefix+"_"+phase) for phase in values]
            require(all(n not in mesh.records or mesh.records[n]["value"].get("kind")=="material-layer/1" for n in names),"Output name is occupied")
            for n,v in zip(names,values.values()):record(n,v)
            return {"layers":names,"components":list(values),"source":template["source"]}
        if key=="set_wipe_pass":
            name=name_of(a["name"]);refs={x["layer"]:x["fraction"] for x in a["affects"]}
            require(name not in refs and len(refs)==len(a["affects"]) and all(mesh.records.get(n,{}).get("value",{}).get("effect") in
                    ("stain","mineral","oil") for n in refs),"Select distinct existing removable layers")
            require(all(mesh.records.get(n,{}).get("value",{}).get("kind")=="surface-region/1" for n in a["targets"]),"Unknown wipe region")
            require(name not in mesh.records or mesh.records[name]["value"].get("kind")=="material-layer/1","Output name is occupied")
            v=wipe_pass(a["targets"],refs,a["path"],a["normal"],a["up"],a["width_mm"],a["pressure"],a["sheen"],a["seed"],a["fiber_mm"])
            record(name,v);return {"name":name,**v}
        if key in ("set_material_layer","tune_material_layer"):
            name=name_of(a["name"]);existing=mesh.records.get(name,{}).get("value")
            require(existing is None or (isinstance(existing,dict) and existing.get("kind")=="material-layer/1"),"Layer name is used by a different record")
            if key=="tune_material_layer":require(existing is not None,"Unknown material layer")
            options=layer_args(existing) if key=="tune_material_layer" else {"refs":[],"source":None,"radius":0.}
            options.update({k:v for k,v in a.items() if k!="name"})
            if "period" not in options:
                src=mesh.records.get(options.get("source"),{}).get("value",{})
                require(isinstance(src,dict) and src.get("kind")=="texture-source/1","Give the procedural texture period in mm")
                options["period"]=src["widthMm"]
            v=layer(**options)
            for k in [*v["targets"],*v["references"],*v["exclude"]]:
                if k=="*" and v["effect"]=="bitmap":continue
                require(mesh.records.get(k,{}).get("value",{}).get("kind")=="surface-region/1","Unknown surface region: "+k)
            if v["source"]:require(mesh.records.get(v["source"],{}).get("value",{}).get("kind")=="texture-source/1","Unknown material source")
            record(name,v);return {"name":name,**v}
        if key=="bake_material_stack":
            name=name_of(a["name"]);require(name!=a["base"] and name not in a["layers"],"Use a separate output paint name")
            old=mesh.records.get(name,{}).get("value",{});require(not old or old.get("application")=="weathered","Keep the original named record")
            p=bake_stack(mesh,mesh.records,a["base"],a["layers"],a.get("ao_radius_mm",35.),a.get("ao_spacing_mm",14.),a.get("ao_directions",24))
            record(name,p);state.setdefault("propProduct","weathered")
            return {"paint":name,"base":p["basePaint"],"layers":p["layerStats"],"ambient":p["aoReport"],"reliefMm":p["reliefRangeMm"]}
        if key=="bake_registered_print":
            from .registered_print import bake as bake_registered
            result=bake_registered(mesh,a["recipe"],name_of(a["name"]))
            state["propProduct"]="decorated";return result
        if key=="inspect_print_mips":
            from .print_proof import audit
            return audit(mesh,a["paint"],a.get("levels"))
        if key=="bake_solid_timber":
            from .timber import bake as bake_timber
            result=bake_timber(mesh,{k:v for k,v in a.items() if k!="name"},name_of(a["name"]))
            state.setdefault("propProduct","base")
            return result
        if key=="inspect_timber_seams":
            from .timber_seams import inspect
            report=inspect(mesh,a["paint"],a.get("bindings_from"),[a["mip"]] if "mip" in a else None)
            continuous=[e for e in report["edges"] if e["kind"]!="joint"]
            return {"summary":report["summary"],"worstEdges":sorted(continuous,key=lambda e:max(e["levels"][-1]),reverse=True)[:20]}
        if key=="preview_material_object":
            from .material_preview import render
            v=mesh.records[a["paint"]]["value"];mode=a.get("mode","pbr");size=a.get("size",512)
            scope=mesh.records[a["region"]]["value"] if a.get("region") else None
            img=render(mesh,v,a["eye"],a["up"],size,mode,scope,a.get("layer"))
            if "compare_to" in a:
                before=render(mesh,mesh.records[a["compare_to"]]["value"],a["eye"],a["up"],size,"pbr",scope)
                pair=Image.new("RGB",(size*2,size));pair.paste(before,(0,0));pair.paste(img,(size,0));img=pair
            buf=BytesIO();img.save(buf,"PNG")
            return self.preview(buf.getvalue(),mode,min(1024,img.width))
        if key=="compare_reference":
            from .reference_compare import comparison
            reference=state["art"].get(a["reference"])
            require(reference is not None,"Use an attached reference ID from texture_catalog")
            raw=(self.folder/"art"/(reference["sha256"]+".png")).read_bytes()
            require(hashlib.sha256(raw).hexdigest()==reference["sha256"],"The attached reference image changed")
            revision=a.get("revision",state["revision"])
            require(0<=revision<=state["revision"],"Choose an existing session revision")
            model=mesh if revision==state["revision"] else asset.load(self.snapshot(revision))
            img,report=comparison(model,raw,**{k:v for k,v in a.items() if k not in ("reference","revision")})
            buf=BytesIO();img.save(buf,"PNG")
            result=self.preview(buf.getvalue(),"reference-comparison",min(1024,img.width))
            result.update(report, revision=revision,reference=a["reference"],referenceSHA256=reference["sha256"])
            state["lastReferenceComparison"]=result
            return result
        if key=="check_model_export":
            from .export import inspect_export
            return inspect_export(mesh,a.get("format","glb"),a.get("chart"),a.get("only_chart",False),
                                  paint_name=a.get("paint"),flat=a.get("flat",False))
        if key=="export_texture_set":
            from .texture_set import export_set
            file=self.folder/"exports"/(name_of(a["name"])+".zip");out=export_set(mesh,a["paint"],file)
            p=mesh.records[a["paint"]]["value"]
            state["textureSet"]={"file":file.name,"paint":a["paint"],"sha256":out["sha256"],
                                 "stack":p.get("stackDigest",p.get("timberInputsSHA256",p.get("sampleInputsSHA256")))}
            return out
        if key=="inspect_prop":
            p=self.part(a.get("component",-1))
            return facts(p,a["kind"],a.get("offset",0),a.get("limit",48))
        if key=="bind_prop_part":
            name=name_of(a["name"])
            r=region(self.domain,a["basis"],a["ids"])
            r.update(role=a["role"],evidence=a["evidence"])
            if "export_node" in a:r["exportNode"]=a["export_node"]
            elif name not in mesh.records and state.get("propProduct")=="weathered" and any(
                    asset.is_paint(item["value"]) for item in mesh.records.values()):
                r["exportNode"]=False
            if "parent" in a:
                parent=mesh.records.get(a["parent"],{}).get("value",{})
                require(parent.get("role") and a["parent"]!=name,"Bind a distinct semantic parent first")
                r["nodeParent"]=a["parent"]
            if "assembly_index" not in mesh.records:record("assembly_index",index_record(self.domain))
            record(name,r)
            return {k:len(v) if k=="faces" else v for k,v in r.items()}
        if key=="select_facing":
            r=facing_region(self.domain,mesh.records[a["part"]]["value"],a["direction"],a["depth_mm"],a["max_angle"])
            r["parent"]=a["part"];record(name_of(a["name"]),r)
            return {k:len(v) if k=="faces" else v for k,v in r.items()}
        if key=="place_panel_print":
            if state.get("propProduct")!="analysis":state["propProduct"]="decorated"
            r=panel_print(self.domain,mesh.records[a["part"]]["value"],a["outward"],a["vertical"],a["placement"],a["width_mm"],a["height_mm"])
            r["part"]=a["part"];record(name_of(a["name"]),r)
            return {k:len(v) if k=="faces" else v for k,v in r.items()}
        if key=="trace_prop_edge":
            if state.get("propProduct")!="analysis":state["propProduct"]="decorated"
            part=mesh.records[a["part"]]["value"]
            r=course(self.domain,part,a["up"],a["front"],a["across"],a["width_mm"],a["top_mm"],a["front_mm"],a.get("contact",False))
            r["part"]=a["part"];record(name_of(a["name"]),r)
            return {k:v for k,v in r.items() if k not in ("segments","sideWitnesses")}|{"nativeSegments":len(r["segments"])}
        if key=="unwrap_prop":
            name=name_of(a["name"]);detail=mesh.records[a["course"]]["value"] if "course" in a else None
            priority=mesh.records[a["priority_region"]]["value"] if "priority_region" in a else None
            require(detail is not None or priority is not None or "boost" not in a,"A density boost needs a named course or region")
            r=auto_atlas(self.domain,a["resolution"],a["gutter"],detail,a.get("boost",1.),
                         target_size=a.get("target_size"),feature_mm=a.get("feature_mm"),min_texels=a.get("min_texels",3.),
                         priority_region=priority);record(name,r)
            return {k:v for k,v in r.items() if not isinstance(v,np.ndarray)}|{"coveredFaces":r["sourceFaces"],"renderCells":len(r["faces"])}
        if key in ("paint_prop","paint_prop_base","decorate_prop"):
            inherited={}
            if key=="decorate_prop":
                base=mesh.records[a["base"]]["value"]
                require(base.get("application")=="base" and base["bindings"]==asset.prop_binding_digest(mesh,None,base["layers"]),
                        "Expected a current base material recipe")
                inherited=base["style"];a={**inherited,"layers":base["layers"],**a}
            atlas=mesh.records[a["atlas"]]["value"];course_name=a.get("course")
            r=mesh.records[course_name]["value"] if course_name is not None else None
            target=mesh.records[r["part"]]["value"] if r is not None else None
            layers=[(mesh.records[layer["part"]]["value"]["faces"],layer["material"],layer.get("grain")) for layer in a["layers"]]
            art=None;style={k:a[k] for k in ("wood","brass","roughness")}
            if inherited:style.update({k:inherited[k] for k in ("up","front") if k in inherited})
            if r is not None:
                state["propProduct"]="decorated"
                art_key=a["art"]
                if art_key not in state["art"]:
                    matches=[k for k,v in state["art"].items() if v["description"]==art_key]
                    require(len(matches)==1,"Choose the art ID returned by draw_brush or attach_art")
                    art_key=matches[0]
                art_hash=state["art"][art_key]["sha256"];art=(self.folder/"art"/(art_hash+".png")).read_bytes()
                style.update(inlay=a["inlay"],repeat_mm=a["repeat_mm"])
            else:
                state.setdefault("propProduct","base");style.update(up=a["up"],front=a["front"])
            p=bake_prop(mesh,atlas,r,target,layers,art,style)
            p.update(chart=a["atlas"],course=course_name,layers=a["layers"],bindings=asset.prop_binding_digest(mesh,course_name,a["layers"]))
            record(name_of(a["name"]),p)
            return {k:p[k] for k in ("application","size","zoneInkTexels","inkWidthMm","subpixelIslands","inkPixels") if k in p}
        if key=="bake_hard_surface":
            mark=a.get("panel");art=None;part=None
            require(bool(mark)==bool(a.get("art")),"Supply both panel and art for a print or omit both for base PBR")
            if mark:
                state["propProduct"]="decorated";part=mesh.records[mark]["value"]["part"]
                require(a["art"] in state["art"],"Use the art ID returned by draw_brush")
                art=(self.folder/"art"/(state["art"][a["art"]]["sha256"]+".png")).read_bytes()
            else:state.setdefault("propProduct","base")
            p=bake_finishes(mesh,mesh.records,a["atlas"],mark,part,a["finishes"],a["default"],a["layers"],art,a["up"],a["front"],a.get("ink_roughness",.48))
            record(name_of(a["name"]),p)
            return {k:p[k] for k in ("application","size","decal","printSizeMm","surfaceInkTexels","subpixelIslands") if k in p}
        if key=="verify_prop":
            p=mesh.records[a["paint"]]["value"]
            require(p.get("kind") in ("prop-paint/1","prop-paint/2"),"Expected an object material")
            atlas=mesh.records[p["chart"]]["value"];r=mesh.records[p["course"]]["value"] if p["course"] is not None else None
            require(asset.chart_digest(atlas)==p["chartDigest"] and p["bindings"]==asset.prop_binding_digest(mesh,p["course"],p["layers"],p.get("part")),"Source binding changed; rebake")
            result={"wholeMesh":len(np.unique(atlas["faces"]))==len(mesh.triangles),"application":p.get("application","decorated"),
                    "occupiedUV":atlas["occupancy"],"islands":atlas["islands"],"chartDigest":p["chartDigest"],"sampling":atlas.get("sampling")}
            if "printRecipe" in p:
                from .print_proof import audit
                evidence=audit(mesh,a["paint"]);result["printCheck"]=evidence
                state.setdefault("propQuality",{})[a["paint"]]=evidence["passed"]
            elif p.get("application")=="weathered":
                evidence=verify_stack(mesh,p);result["stackCheck"]=evidence
                state.setdefault("propQuality",{})[a["paint"]]=evidence["passed"] and evidence["hasVisibleLayers"]
            elif r is not None and r.get("kind")=="panel-print/1":
                result["printCheck"]=print_evidence(mesh,atlas,p,r)
                state.setdefault("propQuality",{})[a["paint"]]=result["printCheck"]["passed"]
            elif r is not None:
                result.update(zoneInkTexels=p["zoneInkTexels"],actualInkWidthMm=p["inkWidthMm"],specifiedWidthMm=r["widthMm"],bevelArcMm=r["bevelArcMm"])
                from .prop_sampling import rail_evidence
                evidence=rail_evidence(mesh,atlas,p,r,mesh.records[p.get("part") or r["part"]]["value"])
                if evidence is not None:
                    result["mipCheck"]=evidence
                    state.setdefault("propQuality",{})[a["paint"]]=evidence["passed"]
            state.setdefault("propChecks",{})[a["paint"]]=self.material_proof(mesh,p)
            return result
        if key=="inspect_mesh":
            n,labels=self.domain.parts
            counts=np.bincount(labels,minlength=n)
            offset=a.get("offset",0); limit=a.get("limit",24)
            require(offset>=0 and 1<=limit<=128,"Invalid component page")
            ids=np.argsort(-counts,kind="stable")[offset:offset+limit]
            return {"task":state["task"],"unit":mesh.meta["unit"],"overview":self.domain.summary(),"vertices":len(mesh.xyz),
                    "components":[{"id":int(i),**self.part(int(i)).summary()} for i in ids],
                    "selection":self.selection.summary(),"records":list(mesh.records),"art":state["art"]}
        if key=="measure_sections":return profile(self.scope(a),a["axis"],a["stations"])
        if key=="sample_geometry":return geometry_sample(self.part(a["component"]),a["count"],a.get("seed",0))
        if key=="fit_sphere":return fit_sphere(self.scope(a),a["axis"],a["interval"])
        if key=="language_reference":
            return {"syntax":"surface 5, one statement per line; named options use JSON-style objects. let, emit, record, if/end, for/in/end. "
                    "IDs are zero based. selection is the GUI selection. saved(name) reads a record.",
                    "operators":{**{k:[t if isinstance(t,str) else t.__name__ for t in sig] for k,(sig,_) in OPS.items()},
                                 "bake_object":["atlasName","courseName","partName","layers","penTile","palette","repeatMm","roughness","model"],
                                 "bake_base":["atlasName","layers","palette","roughness","up","front","model"],
                                 "decorate_base":["atlasName","courseName","partName","baseName","penTile","inlay","repeatMm","model"],
                                 "bake_finishes":["atlasName","panelNameOrNull","partNameOrNull","palette","default","bindings","artOrNull","up","front","inkRoughness","model"],
                                 "print_project":["name","registered print recipe","model"],
                                 "material_layer":["named options (same fields as set_material_layer without name)"],
                                 "dried_deposit":["saved template","rimMm","grainMm (returns .film, .rim and .grains)"],
                                 "wipe_pass":["object with targets, removes, path, normal, up, width_mm; optional pressure, sheen, fiber_mm, seed, protect_print"],
                                 "material_stack":["cleanPaint","orderedLayerNames","aoRadiusMm","aoSpacingMm","rayDirections","model"]},
                    "example":"surface 1\nlet p = component(model,0)\nemit topology(p)"}
        if key=="run_surface":
            before=mesh.records
            _,outputs=execute(a["source"],mesh,domain=self.domain,selection=self.selection)
            invalid=[]
            weather_edit=state.get("propProduct")=="weathered" and any(asset.is_paint(r["value"]) for r in before.values())
            for k,r in mesh.records.items():
                v=r["value"]
                if (weather_edit and k not in before and isinstance(v,dict) and v.get("kind")=="surface-region/1"
                        and "exportNode" not in v):
                    r["value"]={**v,"exportNode":False}
                if not asset.is_paint(v):continue
                chart_key=v["chart"]
                changed=mesh.records.get(chart_key) is not before.get(chart_key)
                target=mesh.records.get(chart_key,{}).get("value")
                if changed and (not asset.is_chart(target) or asset.chart_digest(target)!=v["chartDigest"]):
                    invalid.append(k)
                base_key=v.get("baseRegion")
                if base_key and mesh.records.get(base_key) is not before.get(base_key):
                    from .export import fabric_faces
                    try:fabric_faces(mesh,v)
                    except (ValueError,KeyError):invalid.append(k)
            for k in set(invalid):mesh.records.pop(k)
            return {"outputs":short(outputs),"records":list(mesh.records),"invalidatedPaint":sorted(set(invalid))}
        if key=="mark_landmark":
            name=name_of(a["name"]); require(a["uncertainty"]>=0,"Uncertainty must be nonnegative")
            pt=nearest_surface(self.scope(a),a["position"])
            value={**a,"surfacePoint":pt,"kind":"landmark"}
            record(name,value)
            return value
        if key in ("compare_arm_references","inspect_hand_reach"):
            sh=mesh.records[a["shoulder"]]["value"]
            require(sh.get("kind")=="landmark","Expected a recorded shoulder candidate")
            scope=self.scope(a)
            reach=None;calc=a.copy()
            if not a.get("guide"):
                reach=distal_reach(self.domain,scope,sh["position"],a["axis"],a["tip"],a.get("tip_uncertainty",0))
                if key=="inspect_hand_reach":return reach
                if reach.get("useMeasuredTip"):
                    if a.get("tip_policy","bilateral_if_supported")=="provided":
                        require(a.get("tip_evidence","").strip(),"Explain why the farther paired endpoint is not the hand")
                    else:
                        calc.update(tip=reach["surfaceTip"],tip_uncertainty=reach["tipUncertainty"])
            label=name_of(a["name"])
            require(sh.get("kind")=="landmark" and label!=a["shoulder"],"Expected a distinct shoulder landmark")
            plan=compare_arm(scope,sh,calc)
            plan["evidence"]=a["evidence"]
            plan["tipObservation"]=reach
            plan["providedTip"]=a["tip"]
            plan["scopeHash"]=hashlib.sha256(scope.faces.astype("<u4").tobytes()).hexdigest()
            record(label,plan)
            return plan
        if key in ("trace_band","trace_from_plan"):
            plan=None
            call_args=a
            if key=="trace_from_plan":
                plan=mesh.records[a["plan"]]["value"]
                require(plan.get("kind")=="arm-reference-plan/1","Expected an arm-reference plan")
                shoulder=mesh.records[plan["shoulder"]]["value"]
                require(shoulder.get("position")==plan["shoulderPosition"] and
                        shoulder.get("uncertainty")==plan["shoulderUncertainty"],"Shoulder evidence has changed; replan")
                a={**a,**{k:plan[k] for k in ("component","region","axis","guide")},
                   "limits":a.get("limits",plan["recommendedLimits"]),
                   "support":a.get("support",plan["recommendedSupport"])}
                require(len(a["limits"])==len(a["support"])==2,"Expected station pairs")
                violations=check_contract(plan,a["limits"])
                if violations and not a.get("maximize_extent"):
                    return {"status":"placement_contract_failed","violations":violations,
                            "recommendedLimits":plan["recommendedLimits"],"feasible":plan["feasible"]}
            elif a["name"]+"_intent" in mesh.records:
                previous=mesh.records[a["name"]+"_intent"]["value"]
                if previous.get("planEvidence"):
                    return {"status":"existing_plan_contract","plan":previous["plan"],
                            "action":"Use trace_from_plan with the recorded plan; it accepts terminal_landmark too."}
            name=name_of(a["name"])
            maximum=None
            if "clearance" in a:require("terminal_landmark" in a,"A clearance needs a terminal landmark")
            if "terminal_landmark" in a:
                ref=mesh.records[a["terminal_landmark"]]["value"]
                require(isinstance(ref,dict) and ref.get("kind")=="landmark" and ref["component"]==a["component"],
                        "Terminal landmark belongs to a different surface")
                d=float(a.get("clearance",ref["uncertainty"]))
                require(d>=0 and len(a["limits"])==2,"Invalid terminal constraint")
                maximum=float(station_values(np.array([ref["position"]]),a["axis"],a.get("guide"))[0]-d)
                if a["limits"][1]>maximum+1e-8 and not a.get("maximize_extent"):
                    return {"status":"outside_terminal_envelope","maximumStation":maximum,
                            "landmark":a["terminal_landmark"],"clearance":d}
            scope=self.scope(a)
            if plan:
                require(hashlib.sha256(scope.faces.astype("<u4").tobytes()).hexdigest()==plan["scopeHash"],
                        "Selected surface changed; replan")
            options=[a["limits"]]
            if plan and a.get("maximize_extent"):
                require("limits" not in call_args,"Choose explicit limits or maximized limits")
                options=extent_options(plan,maximum)
                if not options:return {"status":"placement_contract_failed","reason":"No candidate spans the declared minimum"}
            w=None;report={"status":"invalid_support"};tried=[]
            for limits in options:
                if plan and "support" not in call_args:
                    bounds=np.asarray(limits)
                    padding=np.asarray(plan["recommendedSupport"])-plan["recommendedLimits"]
                    supports=[(bounds+factor*padding).tolist() for factor in (1.,.5,1.5,.2)]
                else:supports=[a["support"]]
                for support in supports:
                    if not support[0]<=limits[0]<limits[1]<=support[1]:continue
                    w,report=trace_band(scope,a["axis"],support,limits,a["outward"],a["turns"],a.get("guide"),
                                        open_seam=a.get("open_seam",False),reverse_allowed=a.get("reverse_allowed",False))
                    if plan and w is not None:
                        seg=w.curve.segments
                        inside=classify_core(mesh,np.array([q["face"] for p,q in seg]),plan)
                        lengths=np.linalg.norm(np.array([q["xyz"] for p,q in seg])-np.array([p["xyz"] for p,q in seg]),axis=1)
                        report["preJointCellFraction"]=float(lengths[inside].sum()/lengths.sum())
                        if report["preJointCellFraction"]<.9:
                            w=None
                            report={"status":"excess_joint_boundary_cells","preJointCellFraction":report["preJointCellFraction"],
                                    "coreTerminal":plan["coreTerminal"]}
                    tried.append({"limits":list(limits),"support":support,"status":report["status"]})
                    if w is not None or report["status"]=="excess_joint_boundary_cells":break
                if w is not None:break
            if plan:
                report["supportAttempts"]=tried
                if w is None and not a.get("open_seam") and report.get("topology",{}).get("chi")==1:
                    report["nextEvidence"]="If opposite boundary lips have identical positions, try open_seam=true, reverse_allowed=true."
            if w is not None:
                if plan:
                    span=limits[1]-limits[0]
                    report["axialCoverageOfEstimate"]=span/(plan["elbow"]["median"]-plan["shoulderStation"])
                    report["coverageAtLongerEstimate"]=span/(plan["elbow"]["workingInterval"][1]-plan["minimumStart"])
                    a={**a,"limits":list(limits),"support":support,"requestedTurns":a["turns"],"turns":report["turns"],"planEvidence":plan}
                # Replacing a winding invalidates dependent paint, including its old station mapping.
                mesh.records={k:r for k,r in mesh.records.items() if not
                              (asset.is_paint(r["value"]) and r["value"]["chart"]==name+"_chart")}
                record(name+"_chart",chart(w)); record(name+"_path",w.curve.full())
                record(name+"_intent",{**a,"report":report})
            return report
        if key=="request_art":
            return {"brief":a["brief"],"next":"Host can register generated PNG with attach_art or agent add-image; "
                    "a model may draw its own brush with draw_brush.","available":state["art"]}
        if key=="draw_brush":return self._add_art(state,pen_image(a["width"],a["height"],a["strokes"]),a["name"])
        if key=="attach_art":
            path=Path(a["path"])
            if not path.is_absolute():path=self.folder/"inbox"/path
            path=path.resolve()
            generated=Path(os.environ.get("CODEX_HOME",Path.home()/".codex"))/"generated_images"
            require(path.is_relative_to(self.folder/"inbox") or path.is_relative_to(generated.resolve()),
                    "Attach session-inbox or model-generated artwork. The host can use agent add-image for other files.")
            return self._add_art(state,normalize_image(path.read_bytes()),a["description"])
        if key=="paint_surface":
            name=name_of(a["name"]); winding=name_of(a["winding"]); chart_key=winding+"_chart"
            require(name not in (chart_key,winding+"_intent",winding+"_path"),"Paint name collides with its winding")
            art=state["art"][a["art"]]
            brush=(self.folder/"art"/(art["sha256"]+".png")).read_bytes()
            params={k:v for k,v in a.items() if k not in ("name","winding","art","base_region")}
            base_ids=None
            if "base_region" in a:
                base_ids=np.unique(mesh.records[a["base_region"]]["value"]["faces"])
                require(base_ids.dtype.kind in "iu" and base_ids.ndim==1 and len(base_ids) and base_ids[0]>=0 and
                        base_ids[-1]<len(mesh.triangles) and np.isin(mesh.records[chart_key]["value"]["faces"],base_ids).all(),
                        "Base fabric region must include the complete chart support")
            value=bake(mesh,mesh.records[chart_key]["value"],mesh.records[winding+"_intent"]["value"],brush,**params)
            value.update(chart=chart_key,chartDigest=asset.chart_digest(mesh.records[chart_key]["value"]),
                         winding=winding,artSHA256=art["sha256"],description=art["description"])
            if base_ids is not None:
                value.update(baseRegion=a["base_region"],baseFacesHash=hashlib.sha256(base_ids.astype("<u4").tobytes()).hexdigest())
            record(name,value)
            return short(value)
        if key=="export_glb":
            supplied=a["name"]
            name=name_of(supplied[:-4] if supplied.lower().endswith(".glb") else supplied)
            paint=a["paint"]
            require(paint in mesh.records and asset.is_paint(mesh.records[paint]["value"]),"Unknown paint record")
            file=self.folder/"exports"/(name+".glb")
            value=mesh.records[paint]["value"];only=a.get("only_chart",False)
            info=export_model(mesh,file,value["chart"],only,paint_name=paint)
            if value["kind"] in ("prop-paint/1","prop-paint/2") and not only:
                info["application"]=value.get("application","decorated")
                info["sha256"]=hashlib.sha256(file.read_bytes()).hexdigest()
                state["propExport"]={"file":file.name,"sha256":info["sha256"],"application":info["application"],
                                     "paint":paint,"revision":state["revision"],"signature":self.prop_export_identity(mesh,paint)}
            return info
        if key=="verify_paint":
            paint=mesh.records[a["paint"]]["value"]
            require(asset.is_paint(paint),"Expected a paint record")
            intent=mesh.records[paint["winding"]+"_intent"]["value"]
            ch=mesh.records[paint["chart"]]["value"]
            require(asset.chart_digest(ch)==paint["chartDigest"],"Paint chart has changed")
            areas,bounds=ink_area_by_face(mesh,ch,intent,paint)
            lo,hi=intent["limits"]
            result={"inkArea":float(areas.sum()),"areaUnit":mesh.meta["unit"]+"²","inkStationRange":bounds,
                    "insideStationLimits":lo<=bounds[0]<=bounds[1]<=hi,"inkFaces":int((areas>0).sum()),
                    "turns":intent["turns"],"maxJoinGap":intent["report"]["maxJoinGap"]}
            if "region" in a:
                ids=mesh.records[a["region"]]["value"]["faces"]
                result["fractionInRegion"]=float(areas[ids].sum()/areas.sum())
            if "planEvidence" in intent:
                ids=np.flatnonzero(areas)
                inside=classify_core(mesh,ids,intent["planEvidence"])
                result["inkInPreJointCells"]=float(areas[ids[inside]].sum()/areas.sum())
                result["axialCoverageOfEstimate"]=intent["report"]["axialCoverageOfEstimate"]
                result["referenceContractPassed"]=bool(result["insideStationLimits"] and result["inkInPreJointCells"]>=.9)
                state.setdefault("placementChecks",{})[a["paint"]]={
                    "passed":result["referenceContractPassed"],"proof":self.proof_id(paint,intent)}
            return result
        if key=="view_material":
            value=mesh.records[a["paint"]]["value"];kind=a["map"];size=min(a.get("size",512),1024)
            require(asset.is_paint(value) and kind in value and 64<=size<=1024,"Unknown map or invalid preview size")
            return self.preview(value[kind],kind,size)
        if a["status"] in ("completed","partial") and state.get("propProduct")!="analysis":
            missing=[]
            for k,r in mesh.records.items():
                v=r["value"]
                if not asset.is_paint(v):continue
                if v.get("kind") in ("prop-paint/1","prop-paint/2"):
                    if state.get("propExport") and state["propExport"]["paint"]!=k:continue
                    if state.get("propProduct")=="weathered" and v.get("application")!="weathered":continue
                    if v.get("application")=="weathered":
                        from .export import validate_prop_paint
                        validate_prop_paint(mesh,v)
                    current=self.material_proof(mesh,v)
                    if current!=state.get("propChecks",{}).get(k):missing.append(k)
                    continue
                intent=mesh.records.get(v["winding"]+"_intent",{}).get("value",{})
                if "planEvidence" not in intent:continue
                proof=state.get("placementChecks",{}).get(k,{})
                if not proof.get("passed") or proof.get("proof")!=self.proof_id(v,intent):missing.append(k)
            if missing:return {"status":"verification_required","paint":missing,"action":"Use verify_prop for objects or verify_paint for a winding, or report uncertainty"}
        status=a["status"];expected=state.get("propProduct");receipt=state.get("propExport")
        if expected in ("base","decorated","weathered") and status in ("completed","partial"):
            if not receipt or (receipt["revision"]!=state["revision"] and
                               (receipt["paint"] not in mesh.records or receipt.get("signature")!=self.prop_export_identity(mesh,receipt["paint"]))):
                return {"status":"delivery_required","action":"Verify and export the current decorated or base PBR, or finish as needs_input."}
            output=self.folder/"exports"/receipt["file"]
            if not output.is_file() or hashlib.sha256(output.read_bytes()).hexdigest()!=receipt["sha256"]:
                return {"status":"delivery_required","action":"The GLB has changed or is missing; export again."}
            status="partial" if expected=="decorated" and receipt["application"]=="base" else status
            if state.get("propQuality",{}).get(receipt["paint"]) is False:status="partial"
            if expected=="weathered":
                sets=state.get("textureSet",{});bundle=self.folder/"exports"/sets.get("file","missing")
                if receipt["application"]!="weathered":status="partial"
                elif (sets.get("paint")!=receipt["paint"] or sets.get("stack")!=mesh.records[receipt["paint"]]["value"].get("stackDigest")
                      or not bundle.is_file() or hashlib.sha256(bundle.read_bytes()).hexdigest()!=sets.get("sha256")):
                    return {"status":"texture_set_required","action":"Export the verified material with export_texture_set"}
        state["status"]=status
        state["messages"].append({"role":"assistant","text":a["message"]})
        state["outcome"]={"requestedProduct":expected,"delivery":receipt,"textureSet":state.get("textureSet"),"landmarksAreModelEstimates":any(isinstance(r["value"],dict)
                          and r["value"].get("kind")=="landmark" for r in mesh.records.values()),
                          "paintedLayers":[k for k,r in mesh.records.items() if asset.is_paint(r["value"])]}
        return {"message":a["message"],"status":state["status"],**state["outcome"],"asset":str(self.snapshot(state["revision"]))}

    def preview(self,raw,kind,size):
        require(64<=size<=1024,"Preview size must be 64–1024")
        img=Image.open(BytesIO(raw));img.thumbnail((size,size),Image.Resampling.LANCZOS)
        buf=BytesIO();img.save(buf,"PNG");data=buf.getvalue();sha=hashlib.sha256(data).hexdigest()
        directory=self.folder/"previews";directory.mkdir(exist_ok=True);path=directory/(sha+".png")
        if not path.is_file():path.write_bytes(data)
        return {"previewImage":path.name,"path":str(path),"size":list(img.size),"sha256":sha,"map":kind}


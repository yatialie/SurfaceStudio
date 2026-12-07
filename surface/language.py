"""A small, independently parsed language. Query programs cannot execute host Python."""
import ast
import hashlib
import math
import operator
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .model import SurfaceError, require, triangle_mesh
from .asset import is_chart, is_paint, prop_columns, prop_binding_digest
from .material import pen_image
from .prop_material import bake_prop
from .industrial import recipe, bake_finishes
from .panel import panel_print
from .prop_geometry import facts, facing_region, index_record, region, relationship
from .prop_uv import legacy_atlas
from .intrinsic_uv import layout as intrinsic_layout, sampling_request
from .edge_course import course
from .agent_geometry import nearest_surface, profile
from .queries import band, component_at, components, edge_distance, edge_info, extent, face_info, rims, scan
from .sections import Curve, Section, anchor, nesting, section
from .reeb import reeb, reeb_distance
from .topology import Patch
from .wrap import Wrap, auto_spiral, spiral


TOKEN = re.compile(r"""\s+|\#[^\n]*|"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?|[^\W\d]\w*|->|==|!=|<=|>=|[][{}:,().=<>+*/-]""")
NAME = re.compile(r"[^\W\d]\w*\Z")
COMPARE = {"==": operator.eq, "!=": operator.ne, "<": operator.lt, ">": operator.gt,
           "<=": operator.le, ">=": operator.ge}
MATH = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}
PRECEDENCE = {"or": 1, "and": 2, **dict.fromkeys(COMPARE, 3), "+": 4, "-": 4, "*": 5, "/": 5}


def tokenize(line):
    result = []
    pos = 0
    while pos < len(line):
        m = TOKEN.match(line, pos)
        require(m, f"Unknown token at column {pos+1}")
        s = m.group()
        if not s.isspace() and not s.startswith("#"):
            result.append(s)
        pos = m.end()
    return result


class Tokens:
    def __init__(self, tokens):
        self.tokens, self.pos = tokens, 0

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def pop(self):
        v = self.peek()
        require(v is not None, "Unexpected end of line")
        self.pos += 1
        return v

    def take(self, value):
        if self.peek() == value:
            self.pos += 1
            return True
        return False

    def need(self, value):
        require(self.take(value), f"Expected '{value}'")

    def name(self):
        v = self.pop()
        require(NAME.fullmatch(v), f"Expected identifier, got {v}")
        return v

    def args(self, end):
        args = []
        if not self.take(end):
            args.append(self.expr())
            while self.take(","):
                args.append(self.expr())
            self.need(end)
        return args

    def expr(self, minimum=1):
        t = self.pop()
        if t == "[":
            node = ("list", self.args("]"))
        elif t=="{":
            values={}
            if not self.take("}"):
                while True:
                    key=self.pop();require(key[0] in "'\"","Material option keys must be quoted")
                    key=ast.literal_eval(key);require(key not in values,"Duplicate option "+key)
                    self.need(":");values[key]=self.expr()
                    if self.take("}"):break
                    self.need(",")
            node=("object",values)
        elif t == "(":
            node = self.expr()
            self.need(")")
        elif t in ("+", "-"):
            node = ("sign", t, self.expr(6))
        elif t == "not":
            node = ("not", self.expr(3))
        elif t[0] in "'\"":
            node = ("literal", ast.literal_eval(t))
        elif t[0].isdigit() or t.startswith("."):
            number = float(t) if any(c in t.lower() for c in ".e") else int(t)
            require(type(number) is int or math.isfinite(number), "Numeric literal is not finite")
            node = ("literal", number)
        elif NAME.fullmatch(t):
            if self.take("("):
                node = ("call", t, self.args(")"))
            elif t in ("true", "false", "null"):
                node = ("literal", {"true": True, "false": False, "null": None}[t])
            else:
                node = ("name", t)
        else:
            raise SurfaceError(f"Expected an expression, got {t}")
        while self.peek() in (".", "["):
            if self.take("."):
                node = ("field", node, self.name())
            else:
                self.need("[")
                node = ("index", node, self.expr())
                self.need("]")
        while PRECEDENCE.get(self.peek(), 0) >= minimum:
            op = self.pop()
            node = ("binary", op, node, self.expr(PRECEDENCE[op]+1))
        return node


@dataclass
class Statement:
    line: int
    op: str
    args: list
    body: list


@lru_cache(maxsize=32)
def parse(source):
    root, scopes = [], []
    block = root
    header = False
    for ln, line in enumerate(source.splitlines(), 1):
        try:
            q = Tokens(tokenize(line))
            if q.peek() is None:
                continue
            op = q.name()
            if not header:
                require(op == "surface" and (q.take("1") or q.take("2") or q.take("3") or q.take("4") or q.take("5")) and q.peek() is None, "Expected a Surface 1–5 header")
                header = True
                continue
            if op == "end":
                require(scopes and q.peek() is None, "Unexpected end")
                block = scopes.pop()
                continue
            args = []
            if op in ("let", "record", "vertex", "edge", "face", "for"):
                if op=="record" and q.peek() and q.peek()[0] in "'\"":
                    key=ast.literal_eval(q.pop());require(isinstance(key,str) and key.strip(),"Empty record name");args.append(key)
                else:args.append(q.name())
                q.need("in" if op == "for" else "=")
            if op == "edge":
                args.append(q.name())
                q.need("->")
                args.append(q.name())
            elif op == "face":
                q.need("[")
                refs = []
                for n in range(3):
                    if n:
                        q.need(",")
                    sign = q.pop()
                    require(sign in ("+", "-"), "Face edges require explicit + or -")
                    refs.append((sign, q.name()))
                q.need("]")
                args.append(refs)
            elif op == "unit":
                args.append(q.name())
            elif op in ("let", "record", "vertex", "for", "if", "emit", "assert"):
                args.append(q.expr())
            else:
                raise SurfaceError(f"Unknown statement {op}")
            require(q.peek() is None, f"Unexpected trailing token {q.peek()}")
            st = Statement(ln, op, args, [])
            block.append(st)
            if op in ("for", "if"):
                scopes.append(block)
                block = st.body
        except (ValueError, SyntaxError) as e:
            raise SurfaceError(f"Line {ln}: {e}") from e
    require(header and not scopes, "Missing language header or block end")
    return root


def external(value, full=False):
    if isinstance(value,dict) and value.get("kind")=="material-sample/1":
        from .material_sample import summary
        return summary(value)
    if isinstance(value,dict) and value.get("kind")=="texture-source/1":
        from .texture_source import source_summary
        return source_summary(value)
    if prop_columns(value) and not full:
        return {k:({"rows":len(v)} if isinstance(v,np.ndarray) else v) for k,v in value.items()}
    if is_paint(value):
        return {k:v for k,v in value.items() if not isinstance(v,bytes) and k!="layerMasks"}
    if isinstance(value, Curve):
        return value.full() if full else value.brief()
    if isinstance(value, Patch):
        return {"faces": value.faces.tolist()} if full else value.summary()
    if isinstance(value, (Section, Wrap)):
        result = value.brief()
        if full and isinstance(value, Wrap) and value.curve is not None:
            result["route"] = value.curve.full()
        if full and isinstance(value, Section):
            result["curves"] = [c.full() for c in value.curves]
        return result
    if isinstance(value, list):
        return [external(v, full) for v in value]
    if isinstance(value, dict):
        return {key:external(v, full) for key,v in value.items()}
    if isinstance(value,np.ndarray):
        return value.tolist()
    if isinstance(value,bytes):
        return {"bytes":len(value)}
    if isinstance(value, np.generic):
        return value.item()
    return value


def item(sequence, index):
    require(type(index) is int and 0 <= index < len(sequence), "Index out of range")
    return sequence[index]


def select(patch, ids):
    require(all(type(i) is int for i in ids) and np.isin(ids, patch.faces).all(),
            "Selection requires face IDs inside the patch")
    return Patch(patch.mesh, ids)


def group(patch, idx):
    item(patch.mesh.meta["groups"], idx)
    membership = patch.mesh.data["polygon_groups"][patch.mesh.face_polygons[patch.faces]] == idx
    return Patch(patch.mesh, patch.faces[membership])


def route(w):
    require(w.curve is not None, f"Wrap has status {w.status}")
    return w.curve


def chart(w):
    require(w.uv is not None, f"Wrap has status {w.status}")
    return {"faces": w.faces, "cornerUV": w.uv, "cornerWeightsPattern": w.bases}


def pen_tile(lines,colors,widths):
    require(len(lines)==len(colors)==len(widths)>0,"Each line needs a color and width")
    return pen_image(512,192,[{"points":p,"color":c,"width":w} for p,c,w in zip(lines,colors,widths)])


def pen_brush(width,height,strokes):
    require(all(isinstance(s,list) and len(s)==4 for s in strokes),"Each stroke needs points, color, width and fill")
    return pen_image(width,height,[{"points":p,"color":color,"width":w,"fill":fill} for p,color,w,fill in strokes])


OPS = {
    "assembly_index": ((Patch,),index_record),
    "geometry_page": ((Patch,str,int,int),facts),
    "part_region": ((Patch,str,list),region),
    "part_relation": ((Patch,dict,dict),relationship),
    "facing_region": ((Patch,dict,list,"number","number"),facing_region),
    "unwrap_atlas": ((Patch,int,int),legacy_atlas),
    "unwrap_detail": ((Patch,int,int,dict,"number"),legacy_atlas),
    "intrinsic_atlas": ((Patch,int,int),intrinsic_layout),
    "texel_atlas": ((Patch,int,int),lambda p,n,g:intrinsic_layout(p,n,g,pin_samples=True)),
    "finish_recipe": ((str,str,str,"number",str,"number","number",list),recipe),
    "panel_print": ((Patch,dict,list,list,list,"number","number"),panel_print),
    "sampling_request": ((dict,int,"number","number"),sampling_request),
    "sampled_atlas": ((Patch,int,int,dict),intrinsic_layout),
    "node_parent": ((dict,str),lambda region,parent:{**region,"nodeParent":parent}),
    "export_node": ((dict,bool),lambda region,enabled:{**region,"exportNode":enabled}),
    "edge_course": ((Patch,dict,list,list,"number","number","number","number"),course),
    "contact_course": ((Patch,dict,list,list,"number","number","number","number"),lambda *args:course(*args,contact=True)),
    "pen_tile": ((list,list,list),pen_tile),
    "pen_brush": ((int,int,list),pen_brush),
    "label_region": ((dict,str,str),lambda r,role,evidence:{**r,"role":role,"evidence":evidence}),
    "region_patch": ((Patch,dict),lambda p,r:Patch(p.mesh,np.intersect1d(p.faces,r["faces"]))),
    "surface_region": ((Patch,),lambda p:{"kind":"surface-region/1","faces":p.faces.astype("<u4"),"basis":"selection"}),
    "overview": ((Patch,), lambda p: p.summary()),
    "topology": ((Patch,), lambda p: p.report),
    "components": ((Patch,), components),
    "component": ((Patch, int), lambda p, i: p.component(i)),
    "component_at": ((Patch, int), component_at),
    "extent": ((Patch, list), extent),
    "group": ((Patch, int), group),
    "select": ((Patch, list), select),
    "band": ((Patch, list, "number", "number"), band),
    "across": ((Patch, int, int), lambda p, f, s: p.across(f, s)),
    "face_info": ((Patch, int), face_info),
    "edge_info": ((Patch, int), edge_info),
    "rims": ((Patch,), rims),
    "position": ((Patch, int), lambda p, i: item(p.mesh.xyz, i).tolist()),
    "anchor": ((Patch, int, list), lambda p, f, w: anchor(select(p, [f]).mesh, f, w)),
    "edge_distance": ((Patch, int, int), edge_distance),
    "section": ((Patch, list, "number"), section),
    "nesting": ((Section,), nesting),
    "scan": ((Patch, list, list), scan),
    "reeb": ((Patch, list), reeb),
    "reeb_distance": ((Patch, int), reeb_distance),
    "profile": ((Patch,list,list),profile),
    "nearest_surface": ((Patch,list),nearest_surface),
    "curves": ((Section,), lambda s: s.curves),
    "curve": ((Section, int), lambda s, i: item(s.curves, i)),
    "anchors": ((Curve,), lambda c: c.segments),
    "spiral": ((Patch, int, int, int), spiral),
    "auto_spiral": ((Patch, list, list, int), auto_spiral),
    "route": ((Wrap,), route),
    "chart": ((Wrap,), chart),
    "at_uv": ((Wrap, "number", "number"), lambda w, u, v: w.at_uv(u, v)),
    "count": ((list,), len),
}


def evaluate(node, env):
    kind, *args = node
    if kind == "literal":
        return args[0]
    if kind == "name":
        require(args[0] in env, f"Unknown name {args[0]}")
        return env[args[0]]
    if kind == "list":
        return [evaluate(v, env) for v in args[0]]
    if kind=="object":
        return {k:evaluate(v,env) for k,v in args[0].items()}
    if kind == "sign":
        n = evaluate(args[1], env)
        require(type(n) in (int, float), "Sign requires a number")
        return -n if args[0] == "-" else n
    if kind == "field":
        obj = evaluate(args[0], env)
        if not isinstance(obj,dict):
            obj = external(obj)
        require(isinstance(obj, dict) and args[1] in obj, f"Unknown field {args[1]}")
        return obj[args[1]]
    if kind == "index":
        seq = evaluate(args[0], env)
        require(isinstance(seq, (list,np.ndarray)), "Indexing requires a list")
        v = item(seq, evaluate(args[1], env))
        return v.item() if isinstance(v,np.generic) else v
    if kind == "not":
        value = evaluate(args[0], env)
        require(type(value) is bool, "not expects a boolean")
        return not value
    if kind == "binary":
        op = args[0]
        a = evaluate(args[1], env)
        if op in ("and", "or"):
            require(type(a) is bool, f"{op} expects booleans")
            if (op == "and" and not a) or (op == "or" and a):
                return a
            b = evaluate(args[2], env)
            require(type(b) is bool, f"{op} expects booleans")
            return b
        b = evaluate(args[2], env)
        if op in MATH:
            require(type(a) in (float, int) and type(b) in (float, int), "Arithmetic expects numbers")
            require(op != "/" or b != 0, "Division by zero")
            result = MATH[op](a, b)
            require(type(result) is int or math.isfinite(result), "Non-finite result")
            return result
        require(isinstance(a, (str, float, int, type(None))) and
                isinstance(b, (str, float, int, type(None))), "Compare scalar values")
        return COMPARE[op](a, b)
    name, nodes = args
    vals = [evaluate(v, env) for v in nodes]
    if name=="dried_deposit":
        from .weathering import dried_deposit
        require(len(vals)==3 and isinstance(vals[0],dict),"dried_deposit expects template, rim_mm and grain_mm")
        return dried_deposit(*vals)
    if name=="wipe_pass":
        from .weathering import wipe_pass
        require(len(vals)==1 and isinstance(vals[0],dict),"wipe_pass expects named stroke parameters")
        return wipe_pass(**vals[0])
    if name=="material_layer":
        from .weathering import layer
        require(len(vals)==1 and isinstance(vals[0],dict),"material_layer expects named options")
        opts={"refs":[],"source":None,"radius":0.,**vals[0]}
        if "period" not in opts:
            table={**env["model"].mesh.records,**env["_pending_records"]};src=table.get(opts["source"],{}).get("value",{})
            require(isinstance(src,dict) and src.get("kind")=="texture-source/1","Give the procedural texture period in mm")
            opts["period"]=src["widthMm"]
        return layer(**opts)
    if name=="print_project":
        import copy
        from .registered_print import bake
        require(len(vals)==3 and isinstance(vals[0],str) and isinstance(vals[1],dict) and isinstance(vals[2],Patch) and vals[2].whole,
                "print_project expects output name, physical print recipe and whole model")
        draft=copy.copy(vals[2].mesh);previous={**draft.records,**env["_pending_records"]};draft.records=previous
        result=bake(draft,vals[1],vals[0])
        env["_pending_records"].update({k:v for k,v in draft.records.items() if previous.get(k) is not v})
        return result
    if name=="material_stack":
        from .weathering import bake_stack
        require(len(vals)==6 and isinstance(vals[5],Patch),"material_stack expects clean paint, layer names, AO radius, spacing, directions and model")
        base,layers,radius,spacing,rays,p=vals
        return bake_stack(p.mesh,{**p.mesh.records,**env["_pending_records"]},base,layers,radius,spacing,rays)
    if name=="texel_atlas" and len(vals) in (4,5):
        domain,resolution,gutter,request=vals[:4];boost=vals[4] if len(vals)==5 else 1.
        require(isinstance(domain,Patch) and type(resolution) is int and type(gutter) is int and isinstance(request,dict)
                and type(boost) in (int,float) and 1<=boost<=12,"Invalid texel atlas")
        return intrinsic_layout(domain,resolution,gutter,request,boost,pin_samples=True)
    if name=="bake_finishes":
        require(len(vals)==11,"bake_finishes expects atlas, print, part, palette, default, bindings, art, up, front, ink roughness and model")
        atlas,mark,part,palette,default,layers,art,up,front,rough,domain=vals
        require(isinstance(domain,Patch) and isinstance(palette,list) and isinstance(layers,list) and
                all(isinstance(l,list) and len(l)==2 for l in layers),"Invalid hard-surface material bindings")
        table={**domain.mesh.records,**env["_pending_records"]}
        bindings=[{"part":label,"material":material} for label,material in layers]
        return bake_finishes(domain.mesh,table,atlas,mark,part,palette,default,bindings,art,up,front,rough)
    if name=="sampled_atlas" and len(vals)==5:
        domain,resolution,gutter,request,boost=vals
        require(isinstance(domain,Patch) and type(resolution) is int and type(gutter) is int
                and isinstance(request,dict) and type(boost) in (float,int) and 1<=boost<=12,"Invalid sampled atlas arguments")
        return intrinsic_layout(domain,resolution,gutter,request,boost)
    if name in ("bake_object","bake_base","decorate_base"):
        base=name=="bake_base"
        prior=None
        if base:
            require(len(vals)==7,"bake_base expects atlas, layers, palette, roughness, up, front and model")
            atlas_name,layers,palette,rough,up,front,domain=vals
            course_name=part_name=art=None;repeat=1
        elif name=="decorate_base":
            require(len(vals)==8,"decorate_base expects atlas, course, part, base material, artwork, inlay color, repeat_mm and model")
            atlas_name,course_name,part_name,prior_name,art,color,repeat,domain=vals
            require(isinstance(domain,Patch),"Expected a model")
            table={**domain.mesh.records,**env["_pending_records"]}
            prior=table.get(prior_name,{}).get("value",{})
            require(prior.get("application")=="base" and prior["bindings"]==prop_binding_digest(domain.mesh,None,prior["layers"],records=table),
                    "Expected a current base material")
            layers=[[l["part"],l["material"]]+([l["grain"]] if "grain" in l else []) for l in prior["layers"]]
            st=prior["style"];palette=[st["wood"],st["brass"],color];rough=st["roughness"]
        else:
            require(len(vals)==9,"bake_object expects atlas, course, part, layers, artwork, palette, repeat_mm, roughness and model")
            atlas_name,course_name,part_name,layers,art,palette,repeat,rough,domain=vals
        require(isinstance(domain,Patch) and isinstance(layers,list) and (base or isinstance(art,bytes)) and
                isinstance(palette,list) and (len(palette)==3 or (base and len(palette)==2)),"Invalid material program")
        table={**domain.mesh.records,**env["_pending_records"]}
        require(atlas_name in table,"Record an atlas before baking")
        atlas=table[atlas_name]["value"];r=target=None
        if not base:
            require(course_name in table and part_name in table,"Record a course and its part before decorating")
            r,target=[table[k]["value"] for k in (course_name,part_name)]
            require(r.get("supportDigest")==hashlib.sha256(np.asarray(target["faces"],dtype="<u4").tobytes()).hexdigest()
                    or ("supportDigest" not in r and r.get("part")==part_name),"Course belongs to a different selection")
        require(all(isinstance(l,list) and len(l) in (2,3) and l[0] in table for l in layers),"Unknown material layer part")
        choices=[{"part":l[0],"material":l[1],**({"grain":l[2]} if len(l)==3 else {})} for l in layers]
        style=dict(wood=palette[0],brass=palette[1],roughness=rough)
        if not base:style.update(inlay=palette[2],repeat_mm=repeat)
        if base:style.update(up=up,front=front)
        if prior:style.update({k:prior["style"][k] for k in ("up","front") if k in prior["style"]})
        paint=bake_prop(domain.mesh,atlas,r,target,[(table[l[0]]["value"]["faces"],*l[1:]) for l in layers],art,style)
        paint.update(chart=atlas_name,course=course_name,part=part_name,layers=choices,
                     bindings=prop_binding_digest(domain.mesh,course_name,choices,part_name,table))
        return paint
    if name == "saved":
        require(len(vals) == 1 and isinstance(vals[0], str), "saved expects a record name")
        records = {**env["model"].mesh.records,**env["_pending_records"]}
        require(vals[0] in records, "Unknown saved record")
        return records[vals[0]]["value"]
    if name == "count" and len(vals)==1 and isinstance(vals[0],np.ndarray):
        return len(vals[0])
    require(name in OPS, f"Unknown operation {name}")
    types, fn = OPS[name]
    require(len(types) == len(vals), f"{name} expects {len(types)} arguments")
    for i, (t, v) in enumerate(zip(types, vals), 1):
        ok = type(v) in (int, float) if t == "number" else type(v) is t
        require(ok, f"{name} argument {i} expects {t if t=='number' else t.__name__}")
    return fn(*vals)


def execute(source, mesh=None, *, domain=None, selection=None, observer=None):
    program = parse(source)
    env, vertices, edges, uses, triangles = {}, [], [], [], []
    declarations, expressions = {}, []
    unit, unit_set = "source", False
    for st in program:
        if st.op not in ("unit", "vertex", "edge", "face"):
            expressions.append(st)
            continue
        try:
            require(mesh is None and not expressions, "Geometry declarations must precede queries in a new asset")
            key = st.args[0]
            require(key not in ("model","selection") and key not in env, f"Duplicate or reserved name {key}")
            if st.op == "unit":
                require(not unit_set and key in ("source", "mm", "cm", "m"), "Invalid or repeated unit")
                unit, unit_set = key, True
                continue
            if st.op == "vertex":
                p = evaluate(st.args[1], env)
                require(isinstance(p, list) and len(p)==3 and all(type(x) in (int,float) for x in p),
                        "Vertex expects three numbers")
                env[key] = len(vertices)
                vertices.append(p)
            elif st.op == "edge":
                a, b = st.args[1:]
                require(declarations.get(a) == declarations.get(b) == "vertex", "Edge expects two vertices")
                env[key] = len(edges)
                edges.append([env[a], env[b]])
            else:
                refs, oriented = [], []
                for sign, edge in st.args[1]:
                    require(declarations.get(edge) == "edge", f"Unknown edge {edge}")
                    a, b = edges[env[edge]]
                    refs.append((env[edge]+1)*(1 if sign == "+" else -1))
                    oriented.append((a, b) if sign == "+" else (b, a))
                require(all(oriented[i][1] == oriented[(i+1)%3][0] for i in range(3)),
                        "Face boundary does not close")
                env[key] = len(triangles)
                triangles.append([a for a, b in oriented])
                uses.append(refs)
            declarations[key] = st.op
        except (ValueError, TypeError, IndexError) as e:
            raise SurfaceError(f"Line {st.line}: {e}") from e
    if mesh is None:
        require(vertices, "Declare geometry or supply a surfasset")
        mesh = triangle_mesh(vertices, triangles, unit=unit, explicit=(edges, uses),
                             extra={"source": "surface/1", "frame": "right_handed_xyz", "symbols": env.copy(),
                                    "symbolKinds": declarations.copy()})
    else:
        env.update(mesh.meta.get("symbols", {}))
    require(domain is None or domain.mesh is mesh, "Query domain belongs to a different asset")
    env["model"] = domain if domain is not None else Patch(mesh)
    require(selection is None or selection.mesh is mesh, "Selection belongs to a different asset")
    env["selection"] = selection if selection is not None else env["model"]
    outputs, records = [], {}
    env["_pending_records"]=records

    def run(statements, scope):
        for st in statements:
            try:
                require(st.op in ("let", "record", "emit", "assert", "if", "for"), "Unexpected declaration")
                value = evaluate(st.args[-1], scope)
                if st.op in ("let", "record"):
                    key = st.args[0]
                    require(key not in scope, f"Duplicate name {key}")
                    scope[key] = value
                    if st.op == "record":
                        require(key not in records, f"Duplicate record {key} in this run")
                        records[key] = {"source": source, "value": value if prop_columns(value) or is_chart(value) or is_paint(value) or (isinstance(value,dict) and value.get("kind")=="texture-source/1")
                                        else external(value, full=True)}
                elif st.op == "emit":
                    outputs.append(external(value))
                    if observer is not None:
                        observer(value)
                elif st.op in ("if", "assert"):
                    require(type(value) is bool, f"{st.op} expects a boolean")
                    if st.op == "assert":
                        require(value, "Assertion failed")
                    elif value:
                        run(st.body, scope.copy())
                else:
                    require(isinstance(value, (list,np.ndarray)), "for expects a list")
                    require(st.args[0] not in scope, f"Duplicate loop name {st.args[0]}")
                    for v in value:
                        run(st.body, {**scope, st.args[0]: v.item() if isinstance(v,np.generic) else v})
            except (ValueError, IndexError, TypeError, OverflowError) as e:
                if isinstance(e, SurfaceError) and str(e).startswith("Line "):
                    raise
                raise SurfaceError(f"Line {st.line}: {e}") from e
    run(expressions, env)
    # Publish records only once all assertions and operations have succeeded.
    mesh.records = {**mesh.records, **records}
    return mesh, outputs

import math
from dataclasses import dataclass
from io import BytesIO

import moderngl as gl
import numpy as np
from PIL import Image, ImageColor
from .export import fabric_faces
from .cells import bases
from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtOpenGLWidgets import QOpenGLWidget


@dataclass
class Preview:
    vertices: np.ndarray
    triangles: np.ndarray
    center: np.ndarray
    radius: float
    low: np.ndarray
    high: np.ndarray
    wires: np.ndarray
    points: np.ndarray


def prepare_preview(mesh):
    low, high = mesh.xyz.min(axis=0), mesh.xyz.max(axis=0)
    center = low/2+high/2
    radius = max(float(np.linalg.norm(high-center)), 1e-12)
    pos = np.ascontiguousarray((mesh.xyz-center)/radius, dtype="f4")
    tri = np.ascontiguousarray(mesh.triangles, dtype="u4")
    normals = np.zeros_like(pos)
    for offset in range(0,len(tri),100000):
        rows = tri[offset:offset+100000]
        a,b,c = np.moveaxis(pos[rows],1,0)
        face = np.cross(b-a,c-a)
        for side in range(3):
            np.add.at(normals,rows[:,side],face)
    lengths = np.linalg.norm(normals,axis=1,keepdims=True)
    normals /= np.where(lengths>0,lengths,1)
    wire,points = mesh.loose_primitives
    return Preview(np.column_stack((pos,normals)),tri,center,radius,(low-center)/radius,(high-center)/radius,wire,points)


VERT = """#version 330
in vec3 pos; in vec3 normal;
uniform mat4 mvp; uniform mat3 basis;
out vec3 N; out vec3 P;
void main(){ P=basis*pos; N=basis*normal; gl_Position=mvp*vec4(pos,1); }
"""
FRAG = """#version 330
in vec3 P; in vec3 N; out vec4 frag;
uniform vec3 eye; uniform vec3 pigment;
void main(){
 vec3 n=normalize(N); vec3 v=normalize(eye-P);
 if(dot(n,v)<0.) n=-n;
 vec3 l=normalize(vec3(-.56,.85,.65));
 float diffuse=max(dot(n,l),0.); float fill=max(dot(n,normalize(vec3(.92,.14,-.24))),0.);
 float rim=pow(1.-max(dot(n,v),0.),3.);
 float spec=pow(max(dot(n,normalize(l+v)),0.),40.);
 vec3 col=pigment*(.47+.50*diffuse+.16*fill) + .14*spec + rim*vec3(.10,.14,.16);
 frag=vec4(col,1.);
}
"""
LINE_V = """#version 330
in vec3 pos; uniform mat4 mvp; uniform float bias;
void main(){gl_Position=mvp*vec4(pos,1); gl_Position.z-=bias*gl_Position.w;}
"""
FLAT = """#version 330
uniform vec4 tint; out vec4 frag; void main(){frag=tint;}
"""
STROKE = """#version 330
layout(lines) in; layout(triangle_strip,max_vertices=4) out;
uniform vec2 screen; uniform float stroke;
void main(){
 vec4 a=gl_in[0].gl_Position,b=gl_in[1].gl_Position;
 vec2 d=(b.xy/b.w-a.xy/a.w)*screen; float len=length(d);
 if(len<.0001 || a.w<=0. || b.w<=0.) return;
 vec2 n=vec2(-d.y,d.x)/len*stroke/screen;
 gl_Position=a+vec4(n*a.w,0,0);EmitVertex(); gl_Position=a-vec4(n*a.w,0,0);EmitVertex();
 gl_Position=b+vec4(n*b.w,0,0);EmitVertex(); gl_Position=b-vec4(n*b.w,0,0);EmitVertex();EndPrimitive();
}
"""
PICK_V = """#version 330
in vec3 pos; uniform mat4 mvp; void main(){gl_Position=mvp*vec4(pos,1);}
"""
PICK_F = """#version 330
out vec4 frag;
void main(){uint id=uint(gl_PrimitiveID)+1u;
 frag=vec4(float(id&255u),float((id>>8u)&255u),float((id>>16u)&255u),float((id>>24u)&255u))/255.;}
"""
PAINT_V = """#version 330
in vec3 pos; in vec3 normal; in vec2 uv; in vec4 tangent; uniform mat4 mvp; uniform mat3 basis;
out vec3 N; out vec3 P; out vec2 UV; out vec4 T;
void main(){N=basis*normal; T=vec4(basis*tangent.xyz,tangent.w); P=basis*pos; UV=uv;
gl_Position=mvp*vec4(pos,1); gl_Position.z-=.000018*gl_Position.w;}
"""
PAINT_F = """#version 330
in vec3 N; in vec3 P; in vec2 UV; in vec4 T; uniform vec3 eye;
uniform sampler2D albedo; uniform sampler2D packedMR; uniform bool plain; uniform vec3 baseRGB;
uniform sampler2D normalMap; uniform bool mappedNormal;
uniform sampler2D coatMap; uniform bool hasCoat;
uniform vec3 lightDir[3]; uniform vec3 lightPower[3]; uniform int channel;
uniform vec2 baseRM; out vec4 frag;
vec3 srgb(vec3 c){return mix(12.92*c,1.055*pow(max(c,vec3(0)),vec3(1./2.4))-.055,greaterThan(c,vec3(.0031308)));}
float dg(float nh,float nl,float nv,float rough){
    float a2=pow(max(rough,.055),4.);
    float d=nh*nh*(a2-1.)+1.;
    float vis=nl*sqrt(a2+(1.-a2)*nv*nv)+nv*sqrt(a2+(1.-a2)*nl*nl);
    return a2/(3.14159265*d*d)*.5/max(vis,.0000001);
}
void main(){vec3 n=normalize(N),v=normalize(eye-P);vec3 coatN=n;
vec3 normalRGB=vec3(.5,.5,1.);
if(!plain && mappedNormal){
    vec3 t=normalize(T.xyz-n*dot(n,T.xyz));
    vec3 b=cross(n,t)*sign(T.w);
    normalRGB=texture(normalMap,UV).rgb;
    n=normalize(mat3(t,b,n)*(2.*normalRGB-1.));
}
if(dot(coatN,v)<0.){coatN=-coatN;n=-n;}
vec3 color=plain?baseRGB:texture(albedo,UV).rgb;
vec3 orm=plain?vec3(1.,baseRM):texture(packedMR,UV).rgb;
vec2 coat=(!plain && hasCoat)?texture(coatMap,UV).rg:vec2(0.,.5);
if(channel!=0){
    vec3 display=channel==1?srgb(color):channel==2?normalRGB:vec3(channel==3?orm.g:channel==4?coat.r:coat.g);
    frag=vec4(display,1.);return;
}
float nv=clamp(dot(n,v),.001,1.),cv=clamp(dot(coatN,v),.001,1.);
vec3 f0=mix(vec3(.04),color,orm.b);
float layer=coat.r*(.04+.96*pow(1.-cv,5.));
vec3 linear=((1.-layer)*(color*(1.-orm.b)*(.24+.12*n.y)+f0*.17)+layer*.17)*orm.r;
for(int i=0;i<3;i++){
    vec3 l=lightDir[i],h=normalize(l+v);float nl=max(dot(n,l),0.),cnl=max(dot(coatN,l),0.);
    vec3 f=f0+(1.-f0)*pow(1.-clamp(dot(v,h),0.,1.),5.);
    linear+=lightPower[i]*((1.-layer)*nl*((1.-f)*(1.-orm.b)*color/3.14159265+
        f*dg(clamp(dot(n,h),0.,1.),nl,nv,orm.g))+layer*cnl*dg(clamp(dot(coatN,h),0.,1.),cnl,cv,coat.g));
}
vec3 x=max(linear,vec3(0.));vec3 mapped=clamp(x*(2.51*x+.03)/(x*(2.43*x+.59)+.14),0.,1.);
frag=vec4(srgb(mapped),1.);}
"""


def unit(v):
    return v/max(np.linalg.norm(v),1e-12)


class Viewport(QOpenGLWidget):
    picked = Signal(object)
    backend = Signal(str)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(330,260)
        self.ctx = None
        self.data = self.selection = self.curves = self.curve_faces = None
        self.model_handles, self.curve_handles, self.selected_handles = [], [], []
        self.paint_handles=[]; self.paint_data=None; self.paint_dirty=True
        self.model_dirty = self.curve_dirty = self.selection_dirty = True
        self.z_up = self.wire = False
        self.show_curves = self.show_grid = True
        self.pbr_lighting="neutral";self.pbr_channel=0
        self.preview_camera = None
        self.last = self.origin = QPoint()
        self.reset_view()

    def reset_view(self):
        self.yaw, self.pitch, self.distance = 2.75,.43,3.35
        self.target = np.zeros(3)
        self.look_from(self.preview_camera)

    def look_from(self,camera):
        if isinstance(camera,dict) and self.data is not None:
            points=np.asarray([camera.get("eye"),camera.get("target")],dtype=float)
            if points.shape!=(2,3) or not np.isfinite(points).all() or np.linalg.norm(points[0]-points[1])<1e-9:
                self.update()
                return
            eye,target=points
            offset=(eye-target)/self.data.radius
            target=(target-self.data.center)/self.data.radius
            if self.z_up:
                offset=offset[[0,2,1]]*[1,1,-1]
                target=target[[0,2,1]]*[1,1,-1]
            self.distance=float(np.linalg.norm(offset))
            self.target=target
            self.pitch=math.asin(np.clip(offset[1]/self.distance,-1.,1.))
            self.yaw=math.atan2(offset[0],offset[2])
        self.update()

    def frame_selection(self):
        self.reset_view()
        if self.selection is None or not len(self.selection) or self.data is None:return
        points=self.data.vertices[np.unique(self.data.triangles[self.selection]),:3]
        lo,hi=points.min(0),points.max(0)
        center=(lo+hi)/2
        self.target=np.array([center[0],center[2],-center[1]]) if self.z_up else center.astype(float)
        self.distance=max(.18,float(np.linalg.norm(hi-lo))*.5*3.45)
        self.update()

    def display(self, preview, z_up=False, camera=None):
        self.data, self.z_up = preview,z_up
        self.preview_camera=camera
        self.selection, self.curves, self.curve_faces = None,None,None
        self.highlight = None
        self.paint_data=None;self.paint_dirty=True
        self.model_dirty = self.curve_dirty = self.selection_dirty = True
        self.reset_view()

    def select(self, faces):
        self.selection = faces
        self.selection_dirty = self.curve_dirty = True
        self.paint_dirty=True
        self.highlight = None
        self.update()

    def set_paths(self, lines, faces=None):
        self.curves = lines
        self.curve_faces = faces
        self.curve_dirty = True
        self.update()

    def mark_face(self,face):
        self.highlight = int(face)
        self.curve_dirty = True
        self.update()

    def set_paint(self,mesh=None,chart=None,paint=None):
        self.paint_data=(mesh,chart,paint) if paint is not None else None
        self.paint_dirty=True
        self.update()

    def initializeGL(self):
        self.ctx = gl.create_context(require=330)
        self.solid = self.ctx.program(vertex_shader=VERT,fragment_shader=FRAG)
        self.flat = self.ctx.program(vertex_shader=LINE_V,fragment_shader=FLAT)
        self.stroke = self.ctx.program(vertex_shader=LINE_V,geometry_shader=STROKE,fragment_shader=FLAT)
        self.pick_program = self.ctx.program(vertex_shader=PICK_V,fragment_shader=PICK_F)
        self.paint_program=self.ctx.program(vertex_shader=PAINT_V,fragment_shader=PAINT_F)
        grid = []
        for i in range(-12,13):
            d = i/5
            grid.extend([[-2.4,0,d],[2.4,0,d],[d,0,-2.4],[d,0,2.4]])
        self.grid_buffer = self.ctx.buffer(np.asarray(grid,"f4").tobytes())
        self.grid_vao = self.ctx.vertex_array(self.flat,[(self.grid_buffer,"3f","pos")])
        self.model_dirty = self.curve_dirty = self.selection_dirty = True
        self.backend.emit(str(self.ctx.info.get("GL_RENDERER","OpenGL")))

    @staticmethod
    def clear_handles(handles):
        for resource in reversed(handles):
            resource.release()
        handles.clear()

    def geometry_vaos(self, buffer):
        vao = self.ctx.vertex_array(self.solid,[(self.vbo,"3f 3f","pos","normal")],buffer)
        picker = self.ctx.vertex_array(self.pick_program,[(self.vbo,"3f 12x","pos")],buffer)
        return vao,picker

    def upload(self):
        if self.model_dirty:
            self.clear_handles(self.selected_handles)
            self.clear_handles(self.model_handles)
            self.vbo = self.ctx.buffer(self.data.vertices.tobytes())
            self.model_handles.append(self.vbo)
            self.base_vao = self.base_pick = None
            if self.data.triangles.size:
                idx = self.ctx.buffer(self.data.triangles.tobytes())
                self.base_vao,self.base_pick = self.geometry_vaos(idx)
                self.model_handles.extend([idx,self.base_vao,self.base_pick])
            self.loose_vaos = []
            for indices,mode in [(self.data.wires,gl.LINES),(self.data.points,gl.POINTS)]:
                if indices.size:
                    buf = self.ctx.buffer(indices.astype("u4",copy=False).tobytes())
                    vao = self.ctx.vertex_array(self.flat,[(self.vbo,"3f 12x","pos")],buf)
                    self.model_handles.extend([buf,vao])
                    self.loose_vaos.append((vao,mode))
            self.model_dirty = False
            self.selection_dirty = True
        if self.selection_dirty:
            self.clear_handles(self.selected_handles)
            self.sel_vao = self.sel_pick = None
            if self.selection is not None and len(self.selection):
                idx = self.ctx.buffer(self.data.triangles[self.selection].tobytes())
                self.sel_vao,self.sel_pick = self.geometry_vaos(idx)
                self.selected_handles.extend([idx,self.sel_vao,self.sel_pick])
            self.selection_dirty = False
        if self.curve_dirty:
            self.clear_handles(self.curve_handles)
            self.line_vao = self.highlight_vao = None
            def make_line(pts):
                buf = self.ctx.buffer(np.ascontiguousarray(pts,dtype="f4").tobytes())
                vao = self.ctx.vertex_array(self.stroke,[(buf,"3f","pos")])
                self.curve_handles.extend([buf,vao])
                return vao
            if self.curves is not None and self.curves.size:
                lines = self.curves
                if self.selection is not None and self.curve_faces is not None:
                    lines = lines[np.isin(self.curve_faces,self.selection)]
                if lines.size:
                    self.line_vao = make_line((lines-self.data.center)/self.data.radius)
            if getattr(self,"highlight",None) is not None:
                t = self.data.triangles[self.highlight]
                self.highlight_vao = make_line(self.data.vertices[t[[0,1,1,2,2,0]],:3])
            self.curve_dirty = False
        if self.paint_dirty:
            self.clear_handles(self.paint_handles)
            self.paint_vao=self.fabric_vao=None
            if self.paint_data is not None:
                mesh,chart,paint=self.paint_data
                faces=np.asarray(chart["faces"])
                keep=np.arange(len(faces)) if self.selection is None else np.flatnonzero(np.isin(faces,self.selection))
                fabric=np.setdiff1d(fabric_faces(mesh,paint),faces)
                if self.selection is not None:fabric=np.intersect1d(fabric,self.selection)
                if len(fabric):
                    geo=self.data.vertices[self.data.triangles[fabric]]
                    packed=np.concatenate((geo,np.zeros((*geo.shape[:2],6),dtype="f4")),axis=2)
                    buf=self.ctx.buffer(np.ascontiguousarray(packed).tobytes())
                    self.fabric_vao=self.ctx.vertex_array(self.paint_program,[(buf,"3f 3f 2f 4f","pos","normal","uv","tangent")])
                    self.paint_handles.extend([buf,self.fabric_vao])
                from .material_sample import decode
                self.paint_base=decode(np.array(ImageColor.getrgb(paint["baseColor"]))/255)
                self.paint_rm=(paint["roughness"],paint["metallic"])
                if len(keep):
                    basis=bases(chart)
                    weights=basis[keep%len(basis)].astype("f4")
                    geom=np.einsum("fij,fjk->fik",weights,self.data.vertices[mesh.triangles[faces[keep]]])
                    uv=np.asarray(chart["cornerUV"])[keep].astype("f4")
                    self.paint_has_normal=bool(paint.get("normal"))
                    if self.paint_has_normal:
                        from .tangents import solve_tangents, unit as unit_vectors
                        source=mesh.xyz[mesh.triangles[faces[keep]]]
                        fn=unit_vectors(np.cross(source[:,1]-source[:,0],source[:,2]-source[:,0]))
                        normals=np.broadcast_to(fn[:,None],source.shape).copy()
                        indices=mesh.data["corner_normal"][mesh.data["triangle_corners"][faces[keep]]]
                        valid=indices>=0
                        if valid.any():
                            authored=mesh.data["normals"][indices[valid]]
                            normals[valid]=np.where(np.linalg.norm(authored,axis=1)[:,None]>1e-12,unit_vectors(authored),normals[valid])
                        geom[:,:,3:]=unit_vectors(weights@normals)
                        tangents=solve_tangents(weights@source,geom[:,:,3:],uv)
                    else:
                        tangents=np.zeros((*geom.shape[:2],4),"f4")
                    packed=np.concatenate((geom,uv,tangents),axis=2)
                    buf=self.ctx.buffer(np.ascontiguousarray(packed).tobytes())
                    self.paint_vao=self.ctx.vertex_array(self.paint_program,[(buf,"3f 3f 2f 4f","pos","normal","uv","tangent")])
                    self.paint_handles.extend([buf,self.paint_vao])
                    self.paint_textures=[]
                    self.paint_samplers=[]
                    for key,sampler in (("albedo","albedo"),("metalRough","packedMR"),("normal","normalMap"),("clearcoat","coatMap")):
                        if key not in paint:continue
                        im=Image.open(BytesIO(paint[key])).convert("RGB").transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                        # GL_SRGB8 decodes the base colour before interpolation and mip filtering.
                        tex=self.ctx.texture(im.size,3,im.tobytes(),alignment=1,internal_format=0x8C41 if key=="albedo" else None)
                        tex.repeat_x=False;tex.repeat_y=not paint.get("openSeam",False);tex.build_mipmaps()
                        tex.anisotropy=min(8.,self.ctx.max_anisotropy)
                        self.paint_textures.append(tex);self.paint_handles.append(tex);self.paint_samplers.append(sampler)
            self.paint_dirty=False

    def matrices(self):
        cp = math.cos(self.pitch)
        eye = self.target+self.distance*np.array([cp*math.sin(self.yaw),math.sin(self.pitch),cp*math.cos(self.yaw)])
        z = unit(eye-self.target)
        x = unit(np.cross([0,1,0],z))
        y = np.cross(z,x)
        view = np.eye(4)
        view[:3,:3] = [x,y,z]
        view[:3,3] = -view[:3,:3]@eye
        f = 1/math.tan(math.radians(37)/2)
        near,far = .01,100
        proj = np.array([[f*self.height()/max(self.width(),1),0,0,0],[0,f,0,0],
                         [0,0,(far+near)/(near-far),2*far*near/(near-far)],[0,0,-1,0]])
        basis = np.eye(4)
        if self.z_up:
            basis[:3,:3] = [[1,0,0],[0,0,1],[0,-1,0]]
        return proj@view, basis, eye, x, y

    @staticmethod
    def matrix_uniform(program, name, value):
        program[name].write(np.ascontiguousarray(value.T,dtype="f4").tobytes())

    def paintGL(self):
        if self.ctx is None:
            return
        current = self.ctx.detect_framebuffer(self.defaultFramebufferObject())
        current.use()
        dpr = self.devicePixelRatioF()
        self.ctx.viewport = (0,0,round(self.width()*dpr),round(self.height()*dpr))
        self.ctx.enable(gl.DEPTH_TEST)
        self.ctx.depth_func = "<="
        self.ctx.clear(.102,.119,.137,1,depth=1)
        if self.data is None:
            return
        self.upload()
        vp,basis,eye,_,_ = self.matrices()
        mvp = vp@basis
        if self.show_grid:
            floor = np.eye(4)
            floor[1,3] = self.data.low[2 if self.z_up else 1]-.025
            self.matrix_uniform(self.flat,"mvp",vp@floor)
            self.flat["bias"].value = 0
            self.flat["tint"].value = (.15,.18,.205,1)
            self.ctx.line_width = 1
            self.grid_vao.render(gl.LINES)
        self.matrix_uniform(self.solid,"mvp",mvp)
        self.matrix_uniform(self.solid,"basis",basis[:3,:3])
        self.solid["eye"].value = tuple(eye)
        self.solid["pigment"].value = (.76,.82,.84)
        active = self.base_vao if self.selection is None else self.sel_vao
        if active is not None:
            active.render()
            if self.wire:
                self.ctx.wireframe = True
                self.solid["pigment"].value = (.21,.30,.32)
                active.render()
                self.ctx.wireframe = False
        if self.paint_vao is not None or self.fabric_vao is not None:
            from .pbr_light import rig
            self.ctx.disable_direct(0x8DB9)  # The shader writes display-encoded sRGB.
            dirs,powers=rig(self.pbr_lighting)
            self.paint_program["lightDir"].write(dirs.tobytes())
            self.paint_program["lightPower"].write(powers.tobytes())
            self.paint_program["channel"].value=self.pbr_channel
            self.matrix_uniform(self.paint_program,"mvp",mvp)
            self.matrix_uniform(self.paint_program,"basis",basis[:3,:3])
            self.paint_program["eye"].value=tuple(eye)
            self.paint_program["baseRGB"].value=tuple(self.paint_base)
            self.paint_program["baseRM"].value=self.paint_rm
            if self.fabric_vao is not None:
                self.paint_program["plain"].value=True
                self.fabric_vao.render()
            if self.paint_vao is not None:
                self.paint_program["plain"].value=False
                self.paint_program["mappedNormal"].value=self.paint_has_normal
                self.paint_program["hasCoat"].value="coatMap" in self.paint_samplers
                for i,name in enumerate(self.paint_samplers):
                    self.paint_textures[i].use(i);self.paint_program[name].value=i
                self.paint_vao.render()
        self.matrix_uniform(self.stroke,"mvp",mvp)
        self.stroke["bias"].value = .00008
        self.stroke["screen"].value = (self.width()*dpr,self.height()*dpr)
        if self.selection is None and self.loose_vaos:
            self.matrix_uniform(self.flat,"mvp",mvp)
            self.flat["bias"].value=0
            self.flat["tint"].value=(.64,.91,.78,1)
            self.ctx.point_size=4
            for vao,mode in self.loose_vaos: vao.render(mode)
        if self.show_curves and self.line_vao is not None:
            self.stroke["tint"].value = (1.,.67,.29,1)
            self.stroke["stroke"].value = 3.4*dpr
            self.line_vao.render(gl.LINES)
        if self.highlight_vao is not None:
            self.stroke["tint"].value = (.38,1.,.79,1)
            self.stroke["stroke"].value = 2.3*dpr
            self.highlight_vao.render(gl.LINES)

    def pick(self, point):
        if self.data is None or self.ctx is None:
            return
        self.makeCurrent()
        self.upload()
        vao = self.base_pick if self.selection is None else self.sel_pick
        if vao is not None:
            vp,basis,*_ = self.matrices()
            self.matrix_uniform(self.pick_program,"mvp",vp@basis)
            dpr = self.devicePixelRatioF()
            w,h = round(self.width()*dpr),round(self.height()*dpr)
            fbo = self.ctx.simple_framebuffer((w,h),components=4,dtype="f1")
            fbo.use()
            self.ctx.viewport=(0,0,w,h)
            self.ctx.enable(gl.DEPTH_TEST)
            self.ctx.disable(gl.BLEND)
            fbo.clear(0,0,0,0,depth=1)
            vao.render()
            px = min(w-1,max(0,int(point.x()*dpr)))
            py = min(h-1,max(0,h-1-int(point.y()*dpr)))
            raw = fbo.read(viewport=(px,py,1,1),components=4,alignment=1)
            idx = int.from_bytes(raw,"little")-1
            self.ctx.detect_framebuffer(self.defaultFramebufferObject()).use()
            fbo.release()
            if idx >= 0:
                face=int(idx if self.selection is None else self.selection[idx])
                tri=self.data.vertices[self.data.triangles[face],:3]
                clip=np.column_stack((tri,np.ones(3)))@(vp@basis).T
                self.pick_address=None
                if np.min(clip[:,3])>1e-8:
                    screen=(clip[:,:2]/clip[:,3,None]+1)*[w/2,h/2]
                    pixel=np.array([px+.5,py+.5]);ab=screen[1:]-screen[0]
                    if abs(np.linalg.det(ab))>1e-9:
                        t=(pixel-screen[0])@np.linalg.inv(ab)
                        weights=np.maximum(0,np.r_[1-t.sum(),t]/clip[:,3]);weights/=weights.sum()
                        sides=np.roll(screen,-1,axis=0)-screen
                        along=np.clip(((pixel-screen)*sides).sum(1)/np.maximum((sides*sides).sum(1),1e-12),0,1)
                        side=int(np.argmin(np.linalg.norm(pixel-screen-along[:,None]*sides,axis=1)))
                        self.pick_address=(face,weights,side)
                self.picked.emit(face)
        self.doneCurrent()
        self.update()

    def mousePressEvent(self,event):
        self.last = self.origin = event.position().toPoint()

    def mouseMoveEvent(self,event):
        p = event.position().toPoint()
        d = p-self.last
        self.last = p
        if event.buttons() & Qt.MouseButton.LeftButton:
            self.yaw -= d.x()*.008
            self.pitch = max(-1.48,min(1.48,self.pitch+d.y()*.008))
        elif event.buttons() & (Qt.MouseButton.RightButton|Qt.MouseButton.MiddleButton):
            *_,x,y = self.matrices()
            self.target += (-d.x()*x+d.y()*y)*self.distance*.0015
        self.update()

    def mouseReleaseEvent(self,event):
        if event.button() == Qt.MouseButton.LeftButton and (event.position().toPoint()-self.origin).manhattanLength()<4:
            self.pick(event.position().toPoint())

    def wheelEvent(self,event):
        self.distance = min(30.,max(.18,self.distance*math.exp(-event.angleDelta().y()*.001)))
        self.update()

    def mouseDoubleClickEvent(self,event):
        self.frame_selection()

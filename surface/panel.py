"""Place a bounded screen-print on an actual exposed planar sheet in surface coordinates."""
import hashlib
import numpy as np
import shapely

from .model import require,SurfaceError
from .prop_geometry import geometry,millimetres
from .sections import direction


def _front_polygon(corners,tol):
    result=[]
    for i,a in enumerate(corners):
        b=corners[(i+1)%3]
        if a[2]>tol:result.append(a[:2])
        if (a[2]>tol)!=(b[2]>tol):
            t=(tol-a[2])/(b[2]-a[2]);result.append((a+t*(b-a))[:2])
    return shapely.Polygon(result) if len(result)>=3 else None


def panel_print(patch,region,outward,vertical,placement,width_mm,height_mm,registration=None):
    require(region.get("kind")=="surface-region/1","Expected a named surface region")
    mesh=patch.mesh;g=geometry(mesh);scale=millimetres(mesh)
    require(len(placement)==2 and np.isfinite([*placement,width_mm,height_mm]).all() and
            all(0<=n<=1 for n in placement) and min(width_mm,height_mm)>0,"Invalid print location or size")
    normal=direction(outward);vertical=direction(vertical)
    require(abs(vertical@normal)<.9,"Up direction is too close to the face normal")
    faces=np.asarray(region["faces"],int)
    require(patch.whole or np.isin(faces,patch.faces).all(),"Region is outside the selection")
    facing=faces[g["normals"][faces]@normal>np.cos(np.deg2rad(12))]
    require(len(facing),"No outward facet in this direction; inspect its measured normal")
    facet_ids=np.unique(g["facet"][facing])
    candidates=sorted((facing[g["facet"][facing]==k] for k in facet_ids),
                      key=lambda f:(-float(g["area"][f].sum()),int(f[0])))
    for candidate in candidates:
        n=direction((g["area"][candidate,None]*g["normals"][candidate]).sum(0))
        v=direction(vertical-(vertical@n)*n);u=direction(np.cross(v,n));axes=np.column_stack((u,v,n))
        anchor=g["corners"][candidate[0],0]
        xyz=(g["corners"][candidate]-anchor)@axes*scale
        if np.abs(xyz[:,:,2]).max()>.03:continue
        low=xyz[:,:,:2].min((0,1));high=xyz[:,:,:2].max((0,1))
        half=np.array([width_mm,height_mm])/2
        xy=low+np.asarray(placement)*(high-low)
        if registration is not None:
            xy=registered_center(mesh,registration,anchor,axes,low,high,half,scale)
        rectangle=shapely.box(*(xy-half),*(xy+half))
        area=width_mm*height_mm;tol=max(1e-7,area*1e-9)
        polygons=shapely.polygons(xyz[:,:,:2])
        intersect=shapely.area(shapely.intersection(polygons,rectangle))>1e-12
        if not intersect.any():continue
        support=candidate[intersect];footprint=shapely.union_all(polygons[intersect])
        if rectangle.difference(footprint).area>tol:continue
        center=anchor+axes[:,:2]@xy/scale
        # A parallel first-hit test over the rectangular footprint also checks pieces
        # outside the selected component, and triangles which straddle the support plane.
        local=(g["corners"]-center)@axes*scale
        rect=shapely.box(*(-half),*half)
        coincident=abs(local[:,:,2]).max(1)<=.035
        near=((local[:,:,2].max(1)>.035)|coincident)&(local[:,:,:2].max(1)>-half).all(1)&(local[:,:,:2].min(1)<half).all(1)
        near[candidate]=False
        blocked=False
        for row in np.flatnonzero(near):
            shape=shapely.Polygon(local[row,:,:2]) if coincident[row] else _front_polygon(local[row],.035)
            if shape is not None and shape.area>tol and rect.intersection(shape).area>tol:
                blocked=True;break
        if blocked:continue
        return {"kind":"panel-print/1","faces":np.sort(support).tolist(),"center":center.tolist(),
                "horizontal":u.tolist(),"vertical":v.tolist(),"normal":n.tolist(),"widthMm":float(width_mm),
                "heightMm":float(height_mm),"maxPlaneErrorMm":float(abs(xyz[intersect,:,2]).max()),
                "visibleAreaMm2":float(area),"placement":((xy-low)/(high-low)).tolist() if registration is not None else list(placement),
                **({"registration":registration} if registration is not None else {}),
                "supportDigest":hashlib.sha256(np.asarray(faces,dtype="<u4").tobytes()).hexdigest()}
    raise SurfaceError("No exposed planar rectangle fits at that location. Inspect a facet, change the placement or reduce its size.")


def registered_center(mesh, registration, origin, axes, low, high, half, scale):
    """Align a physical frame edge or center to an independently chosen guide on each axis."""
    require(isinstance(registration,dict) and set(registration)<=set(("x","y")), "Expected x and/or y registration")
    result=(low+high)*.5
    for i,(key,sides) in enumerate((("x",("left","right")),("y",("bottom","top")))):
        spec=registration.get(key,{})
        require(isinstance(spec,dict),"Expected an alignment guide")
        ref=spec.get("ref","center");at=spec.get("at",ref if ref in sides else "center")
        require(at in (*sides,"center"),"Invalid print-frame alignment")
        if ref in (*sides,"center"):
            guide={sides[0]:low[i],sides[1]:high[i],"center":result[i]}[ref]
        else:
            if ref=="region":
                region=mesh.records.get(spec.get("name"),{}).get("value",{})
                require(region.get("kind")=="surface-region/1" and len(region["faces"]),"Unknown alignment reference part")
                pts=mesh.xyz[mesh.triangles[region["faces"]]].reshape(-1,3)
            elif ref=="edge":
                edge=spec.get("id")
                require(type(edge) is int and 0<=edge<len(mesh.data["edges"]),"Select a valid original edge")
                pts=mesh.xyz[mesh.data["edges"][edge]]
            elif ref=="point":
                face=spec.get("face");w=np.asarray(spec.get("weights"),float)
                require(type(face) is int and 0<=face<len(mesh.triangles) and w.shape==(3,) and
                        np.isfinite(w).all() and np.min(w)>=0 and abs(w.sum()-1)<1e-7,"Invalid surface anchor")
                pts=(w@mesh.xyz[mesh.triangles[face]])[None,:]
            else:
                raise SurfaceError("Unknown alignment reference")
            coord=(pts-origin)@axes[:,i]*scale
            if ref=="edge":require(np.ptp(coord)<.05,"Choose an edge parallel to the intended guide")
            guide=(coord.min()+coord.max())*.5
        offset=float(spec.get("offsetMm",0))
        require(np.isfinite(offset),"Invalid physical offset")
        result[i]=guide+offset+{sides[0]:half[i],sides[1]:-half[i],"center":0.}[at]
    return result


def print_coordinates(points,mark,scale):
    p=(points-np.asarray(mark["center"]))*scale
    x=p@mark["horizontal"]/mark["widthMm"]+.5;y=.5-p@mark["vertical"]/mark["heightMm"]
    inside=(x>=0)&(x<=1)&(y>=0)&(y<=1)&(abs(p@mark["normal"])<=.031)
    return x,y,inside


def _bilinear(image,xy):
    h,w=image.shape;xy=np.clip(xy,[0,0],[w-1,h-1])
    lo=np.floor(xy).astype(int);u,v=(xy-lo).T;x,y=lo.T
    xn=np.minimum(x+1,w-1);yn=np.minimum(y+1,h-1)
    return (1-v)*((1-u)*image[y,x]+u*image[y,xn])+v*((1-u)*image[yn,x]+u*image[yn,xn])


def print_evidence(mesh,atlas,paint,mark):
    from io import BytesIO
    from PIL import Image
    contract=atlas.get("sampling") or {};size=contract.get("targetSize",min(1024,atlas["resolution"]))
    width,height=mark["widthMm"],mark["heightMm"];scale=millimetres(mesh)
    nx=int(np.clip(np.ceil(width*5),48,256));ny=int(np.clip(np.ceil(height*5),32,192))
    x,y=np.meshgrid((np.arange(nx)+.5)/nx,(np.arange(ny)+.5)/ny)
    target=np.column_stack((x.ravel(),y.ravel()))
    coords=np.zeros_like(target);covered=np.zeros(len(target),bool)
    faces=atlas["faces"];points=mesh.xyz[mesh.triangles[faces]]
    rows=atlas.get("refinedRows",[])
    if len(rows):points[rows]=atlas["cornerBarycentric"]@points[rows]
    local=(points-mark["center"])@np.column_stack((mark["horizontal"],mark["vertical"]))*scale
    local=local/np.array([width,-height])+.5
    for row in np.flatnonzero(np.isin(faces,mark["faces"])&(local.max(1)>=0).all(1)&(local.min(1)<=1).all(1)):
        a,b,c=local[row];basis=np.stack((b-a,c-a))
        if abs(np.linalg.det(basis))<1e-15:continue
        at=(target-a)@np.linalg.inv(basis);inside=(at.min(1)>=-1e-8)&(at.sum(1)<=1+1e-8)
        uv=atlas["cornerUV"][row];coords[inside]=uv[0]+at[inside]@(uv[1:]-uv[0]);covered|=inside
    img=Image.open(BytesIO(paint["mask"])).convert("L").resize((size,size),Image.Resampling.BOX)
    art=np.asarray(Image.open(BytesIO(paint["artwork"])).convert("RGBA"))[:,:,3].astype(float)/255
    expected=_bilinear(art,target*(np.array(art.shape[::-1])-1))>=.45
    coords[:,1]=1-coords[:,1]
    observed=(_bilinear(np.asarray(img,dtype=float)/255,coords*size-.5)>=.45)&covered
    both=int((expected&observed).sum());union=int((expected|observed).sum())
    iou=both/max(1,union)
    return {"mipSize":int(size),"grid":[nx,ny],"coveredSamples":int(covered.sum()),"expectedSamples":len(target),
            "artworkIoU":iou,"widthMm":width,"heightMm":height,"passed":bool(covered.all() and iou>=.80 and contract.get("budgetMet",True))}

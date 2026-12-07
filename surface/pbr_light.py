"""Fixed studio rigs for the desktop viewport and the CPU material inspector."""
import numpy as np

RIGS={
    "neutral": (((-.78,.78,-.46),(1.13,1.13,1.13)),((.57,.66,.73),(1.62,1.62,1.62)),
                ((-.55,.22,.89),(.74,.74,.74))),
    "side": (((-.87,.30,-.48),(2.85,2.70,2.48)),((.49,.78,.36),(.48,.54,.61)),
             ((.12,.33,-.90),(.70,.73,.78))),
    "studio": (((-.65,.88,-.55),(1.69,1.53,1.34)),((.50,.75,.69),(1.05,1.16,1.31)),
               ((-.29,.27,.86),(.71,.68,.63)))}


def rig(name):
    lights,powers=zip(*RIGS[name])
    lights=np.array(lights)
    return (lights/np.linalg.norm(lights,axis=1)[:,None]).astype("f4"),np.asarray(powers,"f4")


def shade_linear(color,n,view,rough,metal,ao,coat_n,coat,lighting):
    """GGX distribution, correlated Smith visibility and Schlick layer attenuation."""
    def dot(v,d):return np.clip(v@d,0,1)[:,None]
    nv=dot(n,view).clip(.001,1); cv=dot(coat_n,view).clip(.001,1)
    f0=.04*(1-metal)+color*metal
    layer=coat[:,:1]*(.04+.96*(1-cv)**5)
    # Uniform diffuse environment with a vertical gradient plus a neutral specular floor.
    base=(color*(1-metal)*(.24+.12*n[:,1:2])+f0*.17)*ao
    out=base*(1-layer)+layer*.17*ao
    def dg(nh,nl,nv,roughness):
        a2=np.maximum(roughness,.055)**4
        den=nh*nh*(a2-1)+1
        vis=nl*np.sqrt(a2+(1-a2)*nv*nv)+nv*np.sqrt(a2+(1-a2)*nl*nl)
        return a2/(np.pi*den*den)*.5/np.maximum(vis,1e-7)
    directions,powers=rig(lighting)
    for light,power in zip(directions,powers):
        h=view+light
        h=h/max(np.linalg.norm(h),1e-8)
        nl=dot(n,light);cnl=dot(coat_n,light)
        f=f0+(1-f0)*(1-np.clip(view@h,0,1))**5
        out+=power*((1-layer)*nl*((1-f)*(1-metal)*color/np.pi+f*dg(dot(n,h),nl,nv,rough))+
                    layer*cnl*dg(dot(coat_n,h),cnl,cv,coat[:,1:2]))
    x=np.maximum(0,out)
    mapped=np.clip(x*(2.51*x+.03)/(x*(2.43*x+.59)+.14),0,1)
    return np.where(mapped<=.0031308,12.92*mapped,1.055*mapped**(1/2.4)-.055)

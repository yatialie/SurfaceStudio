"""Regenerate the original procedural studio example from an open surface with two rims."""
from pathlib import Path
import numpy as np
from surface import asset
from surface.language import execute
from surface.model import triangle_mesh


def create_demo():
    n, rows = 112, 64
    t, a = np.meshgrid(np.linspace(0,1,rows+1), 2*np.pi*np.arange(n)/n, indexing="ij")
    cuff = np.exp(-((t-.94)/.035)**2)*4.5
    shoulder = np.exp(-((t-.19)/.18)**2)*13
    pleat = (2.5+5*np.sin(np.pi*t)**2)*np.cos(12*a+3*t+1.3*np.sin(2*a-5*t))
    folds = 4*np.sin(7*a-10*t)*np.sin(np.pi*t)**2
    r = 63 - 22*t + shoulder + pleat + folds + cuff
    x = 39*t**2 - 13*np.sin(np.pi*t) + r*np.cos(a)
    y = 108-218*t + 9*np.sin(a+0.4)*(1-t)**3 + 7*t**3*np.cos(a)
    z = 22*t**2 + (.82+.06*t)*r*np.sin(a)
    v = np.stack((x,y,z), axis=-1).reshape(-1,3)
    k = np.arange(rows)[:,None]*n+np.arange(n)
    j = np.arange(rows)[:,None]*n+(np.arange(n)+1)%n
    tris = np.stack((k,j,j+n,k,j+n,k+n),axis=-1).reshape(-1,3)
    mesh = triangle_mesh(v,tris,unit="mm",extra={"frame":"right_handed_xyz"},groups=["褶袖"])
    root = Path(__file__).resolve().parents[1]/"examples"
    execute((root/"pleated.surf").read_text(encoding="utf-8"),mesh)
    asset.save(mesh,root/"pleated.surfasset")


if __name__ == "__main__":
    create_demo()

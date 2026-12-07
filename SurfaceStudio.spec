# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
from runpy import run_path
import shutil

root = Path(SPECPATH)
name = "SurfaceStudio-" + run_path(str(root/"surface/__init__.py"))["__version__"]
a = Analysis([str(root/"studio_entry.py")], pathex=[str(root)],
             binaries=[(str(root/"surface/native/surface_mikk.dll"),"surface/native")],
             datas=[(str(root/"surface/arm_references.json"),"surface"),(str(root/"surface/native/ue_sample_review.py"),"surface/native")],
             hiddenimports=["glcontext.wgl", "ufbx._native"],
             excludes=["matplotlib", "IPython", "tkinter", "scipy.datasets"],
             hookspath=[], hooksconfig={}, runtime_hooks=[], noarchive=False)
pyz = PYZ(a.pure)
common = dict(exclude_binaries=True, strip=False, upx=False, icon=str(root/"packaging/studio.ico"))
gui = EXE(pyz, a.scripts, [], name="SurfaceStudio", console=False, **common)
cli = EXE(pyz, a.scripts, [], name="surf", console=True, **common)
dist = COLLECT(gui,cli,a.binaries,a.datas,strip=False,upx=False,name=name)
shutil.copytree(root/"examples",Path(DISTPATH)/name/"examples",dirs_exist_ok=True)

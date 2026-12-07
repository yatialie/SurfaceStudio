"""Populate and zip the verified Windows onedir build. Run after PyInstaller."""
import hashlib
import importlib.metadata as metadata
import json
import shutil
import sys
from pathlib import Path
from runpy import run_path
from zipfile import ZIP_DEFLATED, ZipFile


root=Path(__file__).resolve().parents[1]
name="SurfaceStudio-"+run_path(str(root/"surface/__init__.py"))["__version__"]
bundle=root/"dist"/name
if not (bundle/"SurfaceStudio.exe").is_file() or not (bundle/"surf.exe").is_file():
    raise SystemExit("Build SurfaceStudio.spec first")
shutil.copytree(root/"examples",bundle/"examples",dirs_exist_ok=True)
for leaf in ("README.md","SPEC.md","AGENT_MODE.md","REFERENCE_SOURCES.md","THIRD-PARTY.md","LICENSE"):
    shutil.copyfile(root/leaf,bundle/leaf)
shutil.copytree(root/"docs",bundle/"docs",dirs_exist_ok=True)
shutil.copyfile(root/"packaging"/"使用说明.txt",bundle/"使用说明.txt")
case=root/"validation"/"print-continuity-090"
concept=bundle/"validation"/case.name/"concept.png"
concept.parent.mkdir(parents=True,exist_ok=True)
shutil.copyfile(case/"concept.png",concept)
notices=bundle/"THIRD-PARTY"
notices.mkdir(exist_ok=True)
shutil.copytree(root/"packaging"/"licenses",notices/"Qt",dirs_exist_ok=True,ignore=shutil.ignore_patterns("llvmpipe"))
shutil.copytree(root/"packaging"/"licenses"/"llvmpipe",notices/"llvmpipe",dirs_exist_ok=True)
python_license=Path(sys.base_prefix)/"LICENSE.txt"
if python_license.is_file():
    shutil.copyfile(python_license,notices/"Python-LICENSE.txt")
for name in ("numpy","scipy","shapely","mapbox-earcut","PySide6-Essentials","shiboken6",
             "moderngl","glcontext","ufbx","PyInstaller","Pillow","filelock"):
    dist=metadata.distribution(name)
    folder=notices/name
    folder.mkdir(exist_ok=True)
    (folder/"version.txt").write_text(f"{name} {dist.version}\n",encoding="utf-8")
    for item in dist.files or []:
        p=Path(str(item))
        if any(word in p.name.lower() for word in ("license","copying","notice")):
            source=Path(dist.locate_file(item))
            if source.is_file() and source.suffix.lower() not in (".py",".pyc",".pyd",".dll"):
                shutil.copyfile(source,folder/("__".join(v for v in p.parts if v not in ("..",".")).replace(":","_")))
mikk=notices/"MikkTSpace"
mikk.mkdir(exist_ok=True)
for leaf in ("mikktspace.h","mikktspace.c","tangent_bridge.c","README.md"):
    shutil.copyfile(root/"surface"/"native"/leaf,mikk/leaf)
extra=root/"packaging"/"ufbx-LICENSE.txt"
if extra.exists():
    shutil.copyfile(extra,notices/"ufbx"/"ufbx-LICENSE.txt")
target=bundle.with_name(bundle.name+"-Windows-x64.zip")
temp=target.with_suffix(".partial")
with ZipFile(temp,"w",compression=ZIP_DEFLATED,compresslevel=5) as z:
    for p in sorted(bundle.rglob("*")):
        if p.is_file():
            z.write(p,Path("SurfaceStudio")/p.relative_to(bundle))
with ZipFile(temp) as z:
    error=z.testzip()
    if error: raise ValueError(f"Archive CRC failure at {error}")
temp.replace(target)
with target.open("rb") as fp:
    digest=hashlib.file_digest(fp,"sha256").hexdigest()
print(json.dumps({"archive":str(target),"bytes":target.stat().st_size,"sha256":digest}))

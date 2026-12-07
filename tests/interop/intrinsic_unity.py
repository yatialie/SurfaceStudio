"""Use the installed Unity editor in an isolated project; never modify the user's game."""
import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from tests.intrinsic_acceptance import OUT
from tests.prop_holdout import dump


def check(editor,fbx,machine=None):
    if machine is not None:
        folder=machine.resolve();result_dir=folder
        config=json.loads((folder/"inspection.json").read_text(encoding="utf-8"))
        source=Path(config["glb"]);triangles=config["triangles"];pairs=config["pairs"];title="Espresso"
        if fbx:raise ValueError("The machine validation uses the delivered GLB")
    else:
        folder=OUT/"E";result_dir=OUT;record=json.loads((folder/"audit.json").read_text(encoding="utf-8"))
        source=folder/"blender/Cabinet.fbx" if fbx else folder/record["file"]
        triangles=record["geometry"]["renderTriangles"];pairs=record["drawerHandlePairs"];title="Cabinet"
    with tempfile.TemporaryDirectory(prefix="studio-040-unity-",ignore_cleanup_errors=True) as tmp:
        project=Path(tmp);scripts=project/"Assets/Editor";scripts.mkdir(parents=True)
        for sub in ("ProjectSettings","Packages"):(project/sub).mkdir()
        version=editor.parents[1].name
        (project/"ProjectSettings/ProjectVersion.txt").write_text(f"m_EditorVersion: {version}\n",encoding="utf-8")
        manifest={"dependencies":{} if fbx else {"com.unity.cloud.gltfast":"6.18.0","com.unity.modules.imageconversion":"1.0.0",
                                                 "com.unity.modules.unitywebrequesttexture":"1.0.0"},
                  "registry":"https://packages.unity.com"}
        dump(project/"Packages/manifest.json",manifest)
        shutil.copyfile(Path(__file__).with_name("IntrinsicNodesCheck.cs"),scripts/"IntrinsicNodesCheck.cs")
        target="Assets/"+title+source.suffix;shutil.copyfile(source,project/target)
        dump(project/"job.json",{"asset":target,"triangles":triangles,"pairs":[{"drawer":a,"handle":b} for a,b in pairs]})
        kind="fbx" if fbx else "glb";log=(result_dir/("unity-"+kind+".log")).resolve()
        proc=subprocess.run([editor,"-batchmode","-force-d3d11","-projectPath",project,"-executeMethod","IntrinsicNodesCheck.Run",
                             "-logFile",log],timeout=420,capture_output=True,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        if proc.returncode or not (project/"result.json").is_file():
            raise RuntimeError(log.read_text(encoding="utf-8",errors="replace")[-2500:])
        result=json.loads((project/"result.json").read_text(encoding="utf-8-sig"))
        result["glTFast"]=None if fbx else "6.18.0"
        dump(result_dir/("unity-"+kind+".json"),result);print(json.dumps(result,ensure_ascii=True))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--editor",type=Path,default=Path("C:/Program Files/Unity/Hub/Editor/2022.3.62f3c1/Editor/Unity.exe"))
    p.add_argument("--fbx",action="store_true");p.add_argument("--machine",type=Path);a=p.parse_args();check(a.editor,a.fbx,a.machine)

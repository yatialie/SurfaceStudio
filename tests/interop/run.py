"""Validate exported assets with the actual Blender and Unity editor importers in a temporary project."""
import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
import numpy as np

from surface import asset
from surface.export import bake_chart, export_model, METRES
from surface.language import execute


def check(blender, unity, version, source, program, chart, output):
    # On Windows the editor's logging helper may retain the log briefly after the actual
    # editor process has returned. This must not mask the importer's verification result.
    with tempfile.TemporaryDirectory(prefix="surface-engine-",ignore_cleanup_errors=True) as temp:
        root = Path(temp)
        mesh = asset.load(source)
        execute(Path(program).read_text(encoding="utf-8-sig"),mesh)
        a = export_model(mesh,root/"chart.glb",chart,True)
        b = export_model(mesh,root/"full.obj",chart)
        scale = METRES[mesh.meta["unit"]]
        selected = bake_chart(mesh,chart,True)
        expected = dict(chartTriangles=a["triangles"],fullTriangles=b["triangles"],
                        chartExtentsMetres=sorted(np.ptp(selected.xyz,axis=0)*scale),
                        fullExtentsMetres=sorted(np.ptp(mesh.xyz,axis=0)*scale))
        (root/"expected.json").write_text(json.dumps(expected),encoding="utf-8")
        here = Path(__file__).resolve().parent
        def launch(args, logfile, seconds):
            with logfile.open("w", encoding="utf-8") as log:
                p = subprocess.run(list(map(str,args)),stdout=log,stderr=subprocess.STDOUT,timeout=seconds)
            if p.returncode:
                raise RuntimeError(logfile.read_text(encoding="utf-8",errors="replace")[-5000:])
        launch([blender,"--background","--factory-startup","--python-exit-code","1","--python",
                here/"blender_check.py","--",root],root/"blender.log",180)
        blender_result = json.loads((root/"blender.json").read_text(encoding="utf-8"))
        project = root/"UnityProject"
        scripts = project/"Assets/Editor"
        scripts.mkdir(parents=True)
        for name in ("chart.fbx","full.obj"):
            shutil.copyfile(root/name,project/"Assets"/name)
        shutil.copyfile(here/"SurfaceImportCheck.cs",scripts/"SurfaceImportCheck.cs")
        for sub in ("ProjectSettings","Packages"):
            (project/sub).mkdir()
        (project/"ProjectSettings/ProjectVersion.txt").write_text(f"m_EditorVersion: {version}\n",encoding="utf-8")
        (project/"Packages/manifest.json").write_text('{"dependencies":{}}',encoding="utf-8")
        log = root/"unity.log"
        try:
            launch([unity,"-batchmode","-nographics","-projectPath",project,
                    "-executeMethod","SurfaceImportCheck.Run","-logFile",log],root/"stdout.log",420)
            result = json.loads((project/"unity-result.json").read_text(encoding="utf-8-sig"))
        except Exception as e:
            tail = log.read_text(encoding="utf-8",errors="replace")[-7000:] if log.exists() else ""
            raise RuntimeError(str(e)+"\n"+tail) from e
        assert result["triangles"] == expected["chartTriangles"], (result,expected)
        assert result["directObjTriangles"] == expected["fullTriangles"], (result,expected)
        for key, bl, engine in (("chartExtentsMetres","chart","chartExtentsMetres"),
                                ("fullExtentsMetres","full","objExtentsMetres")):
            np.testing.assert_allclose(blender_result[bl]["sortedExtentsMetres"],expected[key],rtol=2e-5,atol=2e-6)
            np.testing.assert_allclose(result[engine],expected[key],rtol=2e-5,atol=2e-6)
        report = dict(expected=expected,blender=blender_result,unity=result)
        if output:
            Path(output).write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--blender",required=True)
    p.add_argument("--unity",required=True)
    p.add_argument("--unity-version",required=True)
    p.add_argument("--asset",default="examples/sleeves.surfasset")
    p.add_argument("--program",default="examples/sleeves.surf")
    p.add_argument("--chart",default="sleeveUV")
    p.add_argument("--report")
    a = p.parse_args()
    check(a.blender,a.unity,a.unity_version,a.asset,a.program,a.chart,a.report)

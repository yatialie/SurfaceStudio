"""Run from the project root: python -m tests.scale_probe [radial/axial subdivision count]."""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


def main(n, wrap=False):
    if n < 4:
        raise ValueError("Use at least four subdivisions")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        obj, asset, script = root/"control.obj", root/"control.surfasset", root/"accept.surf"
        angles = np.arange(n)*2*np.pi/n
        ring = np.arange(n)+1
        following = np.roll(ring, -1)
        with obj.open("w", encoding="ascii", newline="\n") as fp:
            for j in range(n+1):
                np.savetxt(fp, np.c_[np.cos(angles), np.sin(angles), np.full(n, j/n)],
                           fmt="v %.17g %.17g %.17g")
            for j in range(n):
                a, b = j*n+ring, j*n+following
                np.savetxt(fp, np.r_[np.c_[a,b,b+n],np.c_[a,b+n,a+n]], fmt="f %d %d %d")
        query = ("surface 1\nlet t = topology(model)\nassert t.annulus\n"
                 "let s = section(model,[0,0,1],0.31001)\nassert count(curves(s)) == 1\n"
                 "assert curve(s,0).closed\nemit t\nemit curve(s,0)\n")
        if wrap:
            query += ('let w = auto_spiral(model,[0,0,1],[1,0,0],1)\nassert w.status == "ok"\n'
                      'emit w\nemit at_uv(w,0.4,0.4)\n')
        script.write_text(query, encoding="utf-8")
        def invoke(*args):
            t = time.monotonic()
            p = subprocess.run([sys.executable,"-m","surface",*map(str,args)], capture_output=True,
                               text=True, check=False)
            if p.returncode != 0:
                raise RuntimeError(p.stderr)
            return json.loads(p.stdout), round(time.monotonic()-t, 2)
        source, t1 = invoke("import", obj, asset, "--unit", "m")
        result, t2 = invoke("run", asset, script)
        assert source["triangles"] == 2*n*n and result[0]["zeroAreaFaces"] == 0
        report = dict(vertices=source["vertices"], faces=source["triangles"],
                      assetBytes=asset.stat().st_size, importSeconds=t1, querySeconds=t2,
                      annulus=result[0]["annulus"], boundaryLoops=result[0]["boundaryLoops"],
                      contourSegments=result[1]["segments"])
        if wrap:
            report.update(winding=result[2]["turns"], routeSegments=result[2]["route"]["segments"],
                          sampledAnchor=result[3])
        print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("subdivisions", nargs="?", type=int, default=720)
    parser.add_argument("--spiral", action="store_true")
    args = parser.parse_args()
    main(args.subdivisions, args.spiral)

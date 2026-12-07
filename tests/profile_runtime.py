"""Profile real import/open/interpret/save paths and persistent-session queries."""
import argparse
import ctypes
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from surface import asset
from surface.language import execute
from surface.topology import Patch
from surface.wrap import Wrap


def peak_mib():
    if sys.platform=="win32":
        class Memory(ctypes.Structure):
            _fields_=[("size",ctypes.c_ulong),("faults",ctypes.c_ulong)]+[
                (k,ctypes.c_size_t) for k in ("peak","current","a","b","c","d","e","f")]
        m=Memory()
        m.size=ctypes.sizeof(m)
        read = ctypes.WinDLL("psapi",use_last_error=True).GetProcessMemoryInfo
        read.argtypes = (ctypes.c_void_p,ctypes.POINTER(Memory),ctypes.c_ulong)
        read.restype = ctypes.c_int
        if not read(ctypes.c_void_p(-1),ctypes.byref(m),m.size):
            raise ctypes.WinError(ctypes.get_last_error())
        return round(m.peak/2**20,1)
    return None


def run_worker(path):
    def timed(fn):
        start=time.perf_counter()
        result=fn()
        return result,time.perf_counter()-start
    mesh,opening=timed(lambda:asset.load(path))
    domain=Patch(mesh)
    topo="surface 1\nassert topology(model).annulus\nemit topology(model).faces"
    _,cold=timed(lambda:execute(topo,mesh,domain=domain))
    warm=[timed(lambda:execute(topo,mesh,domain=domain))[1] for _ in range(15)]
    query=('surface 1\nlet s = section(model,[0,0,1],0.31001)\nassert curve(s,0).closed\n'
           'let w = auto_spiral(model,[0,0,1],[1,0,0],1)\nassert w.status == "ok"\n'
           'record atlas = chart(w)\nemit w.turns')
    _,wrap=timed(lambda:execute(query,mesh,domain=domain))
    target=path.with_name("with-chart.surfasset")
    _,writing=timed(lambda:asset.save(mesh,target))
    other,read_chart=timed(lambda:asset.load(target))
    assert np.array_equal(mesh.records["atlas"]["value"]["cornerUV"],other.records["atlas"]["value"]["cornerUV"])
    record=other.records["atlas"]["value"]
    mapping=Wrap("ok",{},uv=record["cornerUV"],faces=record["faces"],mesh=other,bases=record["cornerWeightsPattern"])
    mapping.at_uv(0.17,0.32)
    _,index_time=timed(lambda:mapping.at_uv(0.45,0.64))
    lookups=[timed(lambda:mapping.at_uv(i/22,0.77))[1] for i in range(1,22)]
    return dict(openSeconds=round(opening,3), firstTopologySeconds=round(cold,3),
                hotTopologyMedianMs=round(statistics.median(warm)*1000,3),
                sectionAndSpiralSeconds=round(wrap,3), chartSaveSeconds=round(writing,3),
                chartReopenSeconds=round(read_chart,3), assetWithChartMiB=round(target.stat().st_size/2**20,2),
                uvIndexSeconds=round(index_time,3),hotUVMedianMs=round(statistics.median(lookups)*1000,3),
                workerPeakMiB=peak_mib())


def benchmark(n):
    with tempfile.TemporaryDirectory(prefix="surface-perf-") as work:
        path=Path(work)
        raw, target = path/"sleeve.obj", path/"sleeve.surfasset"
        ring=np.arange(n)+1
        next_ring=np.roll(ring,-1)
        a=2*np.pi*np.arange(n)/n
        with raw.open("w",encoding="ascii",newline="\n") as f:
            for i in range(n+1):
                np.savetxt(f,np.c_[np.cos(a),np.sin(a),np.full(n,i/n)],fmt="v %.17g %.17g %.17g")
            for i in range(n):
                v,w = ring+i*n,next_ring+i*n
                np.savetxt(f,np.r_[np.c_[v,w,w+n],np.c_[v,w+n,v+n]],fmt="f %d %d %d")
        start=time.perf_counter()
        action=subprocess.run([sys.executable,"-m","surface","import",str(raw),str(target),"--unit","m"],
                              text=True,capture_output=True,check=True)
        elapsed=time.perf_counter()-start
        facts=json.loads(action.stdout)
        with ZipFile(target) as z:
            size=sum(part.file_size for part in z.infolist())
        worker=subprocess.run([sys.executable,"-m","tests.profile_runtime","--worker",str(target)],
                              text=True,capture_output=True)
        if worker.returncode: raise RuntimeError(worker.stderr)
        return dict(vertices=facts["vertices"],triangles=facts["triangles"],source="synthetic indexed cylinder",
                    importSeconds=round(elapsed,3),logicalMiB=round(size/2**20,2),
                    assetMiB=round(target.stat().st_size/2**20,2),**json.loads(worker.stdout))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--worker",type=Path)
    parser.add_argument("--subdivisions",type=int,default=720)
    parser.add_argument("--report",type=Path)
    args=parser.parse_args()
    output=run_worker(args.worker) if args.worker else benchmark(args.subdivisions)
    if args.report: args.report.write_text(json.dumps(output,indent=2),encoding="utf-8")
    print(json.dumps(output))

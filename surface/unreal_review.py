"""Local Unreal MCP review of portable PBR swatches and existing scene cameras."""

from contextlib import suppress
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import uuid

from filelock import FileLock
import numpy as np
from PIL import Image

from .asset import canonical
from .material import png
from .material_sample import channels, map_images, tune
from .model import SurfaceError, require
from .sample_review import contact_sheet, metrics, roughness_trials, source_panels


def config_file():
    home = Path(os.environ.get("APPDATA") or Path.home()/".config")
    return home/"SurfaceStudio"/"unreal-review.json"


def connection():
    path = config_file()
    config = json.loads(path.read_text("utf8")) if path.is_file() else {}
    return {"server":os.environ.get("SURFACE_UNREAL_MCP") or config.get("server") or shutil.which("unreal-mcp") or "",
            "project":os.environ.get("SURFACE_UNREAL_PROJECT") or config.get("project","")}


def configure(server, project=""):
    require(Path(server).is_file(), "Choose the installed Unreal MCP server executable")
    path = config_file()
    path.parent.mkdir(parents=True,exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf8") as file:
            json.dump({"server":str(Path(server).resolve()),"project":str(project)},file,ensure_ascii=False)
        os.replace(tmp,path)
    finally:
        Path(tmp).unlink(missing_ok=True)


class UnrealMCP:
    def __init__(self, config):
        server = config["server"]
        require(server and Path(server).is_file(), "Configure the local Unreal MCP executable in Material Samples or set SURFACE_UNREAL_MCP")
        env = os.environ.copy()
        if config["project"]:
            env["UE_MCP_PROJECT"] = Path(config["project"]).stem
        self.process = subprocess.Popen([server],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                                        env=env,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        self.incoming = queue.Queue()
        self.next_id = 0
        self.reader = threading.Thread(target=self._read,daemon=True)
        self.reader.start()

    def _read(self):
        try:
            for line in self.process.stdout:
                self.incoming.put(json.loads(line))
        except (ValueError,OSError) as exc:
            self.incoming.put({"readerError":str(exc)})
        finally:
            self.incoming.put(None)

    def send(self, message):
        self.process.stdin.write(json.dumps({"jsonrpc":"2.0", **message},ensure_ascii=True).encode()+b"\n")
        self.process.stdin.flush()

    def request(self, method, params, timeout=120):
        self.next_id += 1
        rid = self.next_id
        self.send({"id":rid,"method":method,"params":params})
        deadline = time.monotonic()+timeout
        while True:
            try:
                msg = self.incoming.get(timeout=max(.01,deadline-time.monotonic()))
            except queue.Empty:
                raise SurfaceError("Unreal MCP timed out during "+method) from None
            require(msg is not None, "Unreal MCP server exited during "+method)
            require("readerError" not in msg,"Invalid Unreal MCP response")
            if msg.get("id") != rid:
                require(time.monotonic()<deadline,"Unreal MCP timed out")
                continue
            require("error" not in msg, str(msg.get("error")))
            return msg["result"]

    def tool(self, name, args):
        r = self.request("tools/call",{"name":name,"arguments":args})
        lines = [i["text"] for i in r.get("content",[]) if i.get("type")=="text"]
        require(not r.get("isError"), "Unreal MCP: "+" ".join(lines)[-1600:])
        data = r.get("structuredContent")
        if isinstance(data,dict):
            return data.get("result") if set(data)=={"result"} else data
        require(lines, "Unreal MCP returned an empty response")
        return json.loads(lines[0])

    def close(self):
        with suppress(OSError):
            self.process.stdin.close()
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.reader.join(timeout=1)
        self.process.stdout.close()


PROBE_COLORS = [(225,15,15),(15,225,15),(15,15,225),(225,15,225),(225,225,15)]


def _swatch_glb(sample, roughness, path, index):
    """One physically sized front-facing plane, with U right and V down in the review camera."""
    _,fields = channels(tune(sample,{"roughness":roughness}))
    maps = map_images(fields)
    w,h = np.asarray(sample["sizeMm"])/(2*max(sample["sizeMm"]))
    iw,ih = maps["albedo"].size
    strip = max(5,round(ih*.18))
    h *= (ih+strip)/ih
    for role,img in list(maps.items()):
        fill = {"albedo":(0,0,0),"metalRough":(255,235,0),"normal":(128,128,255)}[role]
        marked = Image.new("RGB",(iw,ih+strip),fill)
        marked.paste(img,(0,strip))
        if role=="albedo":
            for j in range(5):
                marked.paste(PROBE_COLORS[(index+j)%5],(round(iw*j/5),0,round(iw*(j+1)/5),strip))
        maps[role] = marked
    data = bytearray()
    views, accessors = [], []
    def blob(raw, target=None):
        data.extend(b"\0"*(-len(data)%4))
        view = {"buffer":0,"byteOffset":len(data),"byteLength":len(raw)}
        if target:
            view["target"]=target
        views.append(view)
        data.extend(raw)
        return len(views)-1
    geometry = [([[0,h,-w],[0,h,w],[0,-h,w],[0,-h,-w]],"VEC3","<f4"),
                ([[-1,0,0]]*4,"VEC3","<f4"), ([[0,0,1,-1]]*4,"VEC4","<f4"),
                ([[0,0],[1,0],[1,1],[0,1]],"VEC2","<f4"), ([0,2,1,0,3,2],"SCALAR","<u2")]
    for i,(array,kind,dtype) in enumerate(geometry):
        a = np.asarray(array,dtype=dtype)
        acc = {"bufferView":blob(a.tobytes(),34963 if i==4 else 34962),"componentType":5123 if i==4 else 5126,
               "count":len(a),"type":kind}
        if i==0:
            acc.update(min=a.min(0).tolist(),max=a.max(0).tolist())
        accessors.append(acc)
    images = [{"bufferView":blob(png(maps[k])),"mimeType":"image/png","name":path.stem+"_"+k} for k in ("albedo","metalRough","normal")]
    data.extend(b"\0"*(-len(data)%4))
    name = path.stem
    doc = {"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"name":name,"mesh":0}],
           "meshes":[{"name":name,"primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"TANGENT":2,"TEXCOORD_0":3},
                                                "indices":4,"material":0}]}],
           "materials":[{"name":name+"_PBR","doubleSided":True,"pbrMetallicRoughness":{"baseColorTexture":{"index":0},
                        "metallicRoughnessTexture":{"index":1},"roughnessFactor":1,"metallicFactor":1},
                         "normalTexture":{"index":2},"occlusionTexture":{"index":1}}],
           "textures":[{"source":i} for i in range(3)],"images":images,"accessors":accessors,"bufferViews":views,
           "buffers":[{"byteLength":len(data)}]}
    header = canonical(doc)
    header += b" "*(-len(header)%4)
    path.write_bytes(struct.pack("<4sIIII",b"glTF",2,28+len(header)+len(data),len(header),0x4e4f534a)+header+
                     struct.pack("<II",len(data),0x004e4942)+data)
    return strip/ih


def _execute(folder, spec, config):
    payload = (Path(__file__).parent/"native"/"ue_sample_review.py").read_text("utf8")
    spec = {**spec,"job":uuid.uuid4().hex,"folder":str(folder)}
    script = f"review = {{'JOB': {spec!r}}}\nexec({payload!r},review)\nresult = review['result']"
    client = UnrealMCP(config)
    try:
        client.request("initialize",{"protocolVersion":"2025-06-18","capabilities":{},
                       "clientInfo":{"name":"surface-studio","version":"0.11.0"}},30)
        client.send({"method":"notifications/initialized"})
        status = client.tool("ue_status",{})
        expected = config["project"]
        live = Path(status["project_file"])
        if expected:
            match = live.resolve()==Path(expected).resolve() if Path(expected).parent!=Path(".") else live.stem.casefold()==Path(expected).stem.casefold()
            require(match, f"Unreal MCP is connected to {live}, expected {expected}")
        started = client.tool("ue_exec_python",{"code":script})
        require(started.get("job")==spec["job"],"Unreal did not accept the material review")
        deadline = time.monotonic()+110
        receipt = folder/"result.json"
        while not receipt.is_file() and time.monotonic()<deadline:
            time.sleep(.25)
        require(receipt.is_file(), "Unreal did not finish the material capture")
        report = json.loads(receipt.read_text("utf8"))
        require(report.get("ok"),report.get("error","Unreal capture failed"))
        return {**report,"engine":status.get("engine_version"),"project":str(live)}
    finally:
        client.close()


def unreal_review(sample, candidates=None, *, camera=None, quad=None, size=(768,512), exposure_ev=None, config=None):
    from .material_sample import FULL
    from .sample_review import compare_capture
    config = connection() if config is None else config
    require(isinstance(size,(list,tuple)) and len(size)==2 and all(type(n) is int and 64<=n<=2048 for n in size),
            "Choose a capture size between 64 and 2048 px")
    require(exposure_ev is None or (np.isfinite(exposure_ev) and -12 <= exposure_ev <= 20), "Invalid exposure EV")
    trials = roughness_trials(sample,candidates)
    with FileLock(str(Path(tempfile.gettempdir())/"surface-studio-unreal-review.lock"),timeout=120):
        with tempfile.TemporaryDirectory(prefix="surface-ue-review-") as tmp:
            folder=Path(tmp)
            if camera:
                capture = _execute(folder,dict(mode="scene",camera=camera,size=list(size),exposure=exposure_ev),config)
                raw=(folder/"scene.png").read_bytes()
                image,report=compare_capture(sample,raw,quad or FULL)
                return image,{**report,"renderer":"Unreal scene","capture":capture,"captureSHA256":hashlib.sha256(raw).hexdigest()},raw
            mm = np.asarray(sample["sizeMm"])
            dims = np.maximum(16,np.rint(mm/max(mm)*min(max(size),768)).astype(int)).tolist()
            for i,r in enumerate(trials):
                strip_ratio = _swatch_glb(sample,r,folder/f"Swatch{i}.glb",i)
            strip = max(1,round(dims[1]*strip_ratio))
            capture = _execute(folder,dict(mode="lab",trials=trials,mm=mm.tolist(),size=[dims[0],dims[1]+strip],strip=strip,
                                           exposure=5. if exposure_ev is None else exposure_ev),config)
            photo,zones,first=source_panels(sample)
            cols,stats=[first],[]
            for i,r in enumerate(trials):
                box=(0,strip,dims[0],dims[1]+strip)
                with Image.open(folder/f"neutral{i}.png") as im: neutral=im.convert("RGB").crop(box)
                with Image.open(folder/f"side{i}.png") as im: side=im.convert("RGB").crop(box)
                cols.append((f"粗糙度 {r:.2f}",[("UE 中性光",neutral),("UE 侧光",side)]))
                stats.append({"roughness":r,"neutral":metrics(photo,neutral.resize(photo.size),zones)})
            return contact_sheet(cols),{"renderer":"Unreal material lab","referenceDigest":sample["digest"],
                                        "candidates":stats,"lighting":["neutral","side"],"capture":capture},None

"""Measure completed native GPU redraws while orbiting an indexed million-triangle mesh."""
import json
import statistics
import sys
import time
from pathlib import Path
import numpy as np
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from surface.model import triangle_mesh
from surface.studio import configure
from surface.viewport import Viewport, prepare_preview


class MeasuredViewport(Viewport):
    frames=0
    def paintGL(self):
        super().paintGL()
        self.frames+=1


def run():
    configure()
    app=QApplication([])
    view=MeasuredViewport()
    view.resize(960,640)
    view.show()
    QTest.qWait(150)
    n=720
    u,v=np.meshgrid(np.arange(n)*2*np.pi/n,np.linspace(-1,1,n+1))
    pos=np.stack((np.cos(u)*.65,v,np.sin(u)*.65),axis=-1).reshape(-1,3)
    k=np.arange(n)[:,None]*n+np.arange(n)
    j=np.arange(n)[:,None]*n+(np.arange(n)+1)%n
    mesh=triangle_mesh(pos,np.stack((k,j,j+n,k,j+n,k+n),axis=-1).reshape(-1,3))
    start=time.perf_counter()
    preview=prepare_preview(mesh)
    prep=time.perf_counter()-start
    view.display(preview)
    view.repaint()
    QTest.qWait(120)
    times=[]
    for i in range(35):
        start=time.perf_counter()
        prev=view.frames
        view.yaw+=.045
        view.repaint()
        app.processEvents()
        assert view.frames>prev
        view.makeCurrent()
        view.ctx.finish()
        view.doneCurrent()
        if i>=5: times.append((time.perf_counter()-start)*1000)
    result=dict(triangles=len(mesh.triangles),gpu=view.ctx.info["GL_RENDERER"],
                framebuffer=[round(view.width()*view.devicePixelRatioF()),round(view.height()*view.devicePixelRatioF())],
                frames=len(times),previewPreparationSeconds=round(prep,3),
                medianRedrawMs=round(statistics.median(times),2),p95RedrawMs=round(float(np.percentile(times,95)),2))
    view.close()
    app.processEvents()
    return result


if __name__=="__main__":
    result=run()
    if len(sys.argv)>1: Path(sys.argv[1]).write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result))

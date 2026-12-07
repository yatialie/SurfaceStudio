"""Drive the production wood workflow from a blank swatch through rebake."""
from pathlib import Path
import tempfile

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from surface import asset
from surface.material_workbench import MaterialWorkbench
from surface.precision import install
from surface.studio import EXAMPLES
from surface.timber_ui import BindingDialog
from tests.test_props import board


def run(studio,app,pump,screenshot=None):
    studio.open_path(EXAMPLES/"Bindery-Layered-PBR-0130.surfasset")
    pump(app,lambda:not studio.busy)
    assert "pbrLayers" in studio.mesh.records[studio.paint_name]["value"]["timberRecipe"]
    for action in studio.pbr_menu.actions():
        if not action.isSeparator():
            action.trigger();app.processEvents()
            assert not studio.viewport.grabFramebuffer().isNull()
    studio.inspect_pbr("side",0)
    if screenshot:
        studio.grab().save(str(Path(screenshot).with_name("Layered-Studio.png")))
    errors=[]
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/"metric.surfasset";m=board()
        install(m,"Metric",{"rates":[800,400,200]});asset.save(m,path)
        studio.open_path(path);pump(app,lambda:not studio.busy)
        for editing in (False,True):
            def fields():
                d=QApplication.activeModalWidget()
                try:
                    assert isinstance(d,BindingDialog) and d.mode.currentData()
                    d.name.setText("GUI Timber")
                    if not editing:
                        d.chart.setCurrentIndex(d.chart.findData("Metric"))
                        d.fields["coat","amount"].setValue(.74)
                    else:
                        assert d.fields["coat","amount"].value()==.74
                        d.fields["coat","amount"].setValue(0.)
                    d.tabs.setCurrentIndex(4)
                    d.go.click()
                except BaseException as exc:
                    errors.append(exc);d.reject()
            def workbench():
                w=QApplication.activeModalWidget()
                try:
                    assert isinstance(w,MaterialWorkbench)
                    if editing:
                        assert w.wood_list.isVisible() and w.wood_list.count()==4
                        w.wood_list.setCurrentRow(3)
                    QTimer.singleShot(60,fields)
                    w.choose("timber")
                except BaseException as exc:
                    errors.append(exc);w.reject()
            QTimer.singleShot(60,workbench)
            studio.material_workbench();pump(app,lambda:not studio.busy)
            if errors:raise errors[0]
            value=studio.mesh.records["GUI Timber"]["value"]
            if not editing:initial=value
        for key in ("albedo","metalRough","normal","relief"):
            assert initial[key]==value[key],key
        assert initial["clearcoat"]!=value["clearcoat"]
        saved=Path(td)/"ready.surfasset"
        studio.save_path(saved);pump(app,lambda:not studio.busy)
        assert asset.load(saved).format_version==8
    return ["fixed-side-GGX","viewport-PBR-channels","procedural-timber-from-blank","independent-coat-rebake","version-8-save"]

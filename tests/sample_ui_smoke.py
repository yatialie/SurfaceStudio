"""Exercise the normal desktop photo, review, bake and save workflow."""

from pathlib import Path
import tempfile

from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from surface import asset
from surface.material_sample import load_package
from surface.sample_ui import SampleDialog
from surface.studio import EXAMPLES


def run(studio, app, pump, screenshot=None):
    studio.open_path(EXAMPLES/"Wall-blank-0110.surfasset")
    pump(app,lambda:not studio.busy)
    failed=[]
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        source=load_package(EXAMPLES/"material-samples"/"浅绿墙裙.surfsample")
        photo=folder/"wall.png"
        photo.write_bytes(source["media"]["reference"])

        def drive():
            d=QApplication.activeModalWidget()
            try:
                assert isinstance(d,SampleDialog), "Material samples did not open from the main window"
                d.load_photo(photo)
                d.sample_name.setText("UI wall sample")
                d.width_mm.setValue(1000);d.height_mm.setValue(300)
                d.preset.setCurrentIndex(d.preset.findData("painted_wall"))
                def click(x,y):
                    bounds=d.canvas.bounds()
                    pt=QPointF(bounds.x()+x*bounds.width(),bounds.y()+y*bounds.height()).toPoint()
                    QTest.mouseClick(d.canvas,Qt.MouseButton.LeftButton,pos=pt)
                for x,y in ((.02,.02),(.98,.025),(.97,.97),(.025,.96)):
                    click(x,y)
                assert len(d.canvas.quad)==4 and not d.canvas.is_default
                d.mode.setCurrentIndex(d.mode.findData("wear"))
                for x,y in ((.65,.25),(.85,.22),(.86,.68),(.63,.65)):
                    click(x,y)
                d.canvas.finish_zone()
                assert len(d.canvas.zones)==1
                d.register_sample();pump(app,lambda:d.future is None)
                assert d.library.currentText()=="UI wall sample",d.status.text()
                d.controls["roughness"].setValue(.49);d.save_params()
                d.tabs.setCurrentIndex(3);d.trial(False);pump(app,lambda:d.future is None)
                assert d.trials.count()==3 and not d.view.source.isNull(),d.status.text()
                d.trials.setCurrentIndex(2)
                chosen=d.trials.currentData();d.accept_trial()
                actual=studio.mesh.records["UI wall sample"]["value"]
                assert actual["params"]["roughness"]==chosen and actual["selection"]["renderer"]=="Surface Studio"
                d.tabs.setCurrentIndex(2)
                d.output.setText("UI wall PBR");d.res.setCurrentText("256")
                d.band.setChecked(True);d.upper.setValue(1260);d.add_binding()
                d.bake();pump(app,lambda:d.future is None)
                assert studio.paint_name=="UI wall PBR" and studio.dirty,d.status.text()
                if screenshot:
                    d.tabs.setCurrentIndex(3);d.trial(False);pump(app,lambda:d.future is None)
                    app.processEvents()
                    assert d.grab().save(str(screenshot))
            except BaseException as exc:
                failed.append(exc)
            finally:
                if isinstance(d,SampleDialog):
                    pump(app,lambda:d.future is None)
                    d.reject()

        QTimer.singleShot(50,drive)
        studio.sample_btn.click()
        if failed:raise failed[0]
        path=folder/"GUI-Wall.surfasset"
        studio.save_path(path);pump(app,lambda:not studio.busy)
        restored=asset.load(path)
        assert restored.format_version==7
        assert restored.records["UI wall PBR"]["value"]["sampleRecipe"]["bindings"][0]["height_band_mm"]==[0,1260]
    return ["photo-quad","wear-polygon","roughness-trial-writeback","height-band-bake","version-7-save"]

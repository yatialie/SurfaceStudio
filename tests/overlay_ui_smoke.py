"""Test the user-visible source generation, surface placement and editable rebake path."""
from pathlib import Path
import tempfile
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from surface import asset
from surface.overlay_ui import OverlayDialog,PlacementDialog
from surface.studio import EXAMPLES
from tests.test_pbr_overlays import blank


def run(studio,app,pump,screenshot=None):
    studio.open_path(EXAMPLES/"Bindery-Aging-0140.surfasset");pump(app,lambda:not studio.busy)
    paint=studio.mesh.records[studio.paint_name]["value"]
    assert paint["bitmapStack"] and len(paint["stackLayers"])>=10
    if screenshot:
        app.processEvents();assert studio.grab().save(str(Path(screenshot).with_name("Aged-Studio.png")))
    errors=[]
    with tempfile.TemporaryDirectory() as td:
        example=Path(td)/"small.surfasset";asset.save(blank(),example);studio.open_path(example);pump(app,lambda:not studio.busy)
        def exercise():
            d=QApplication.activeModalWidget()
            try:
                assert isinstance(d,OverlayDialog)
                d.kind.setCurrentIndex(d.kind.findData("engraving"));d.letters.setText("林 97")
                d.width.setValue(48.);d.height.setValue(22.);d.pixels.setValue(200);d.art_name.setText("Hand inscription")
                d.generate();pump(app,lambda:d.future is None)
                assert set(d.current_source()["maps"])>={"albedo","coverage","height","roughness"}
                if screenshot:
                    d.channel.setCurrentIndex(d.channel.findData("height"));app.processEvents()
                    assert d.grab().save(str(Path(screenshot).with_name("Overlay-Editor.png")))
                def locate():
                    p=QApplication.activeModalWidget()
                    try:
                        assert isinstance(p,PlacementDialog);p.name.setText("carve");p.check()
                    except BaseException as exc:
                        errors.append(exc);p.reject()
                QTimer.singleShot(70,locate)
                d.add_layer();assert d.list.count()==1
                d.output.setText("Weathered");d.bake();pump(app,lambda:d.future is None)
                first=studio.mesh.records["Weathered"]["value"]
                assert first["totalRelief"] and first["layerStats"]["carve"]["peakAlpha"]>.3
                d.strength.setValue(.27);d.bake();pump(app,lambda:d.future is None)
                second=studio.mesh.records["Weathered"]["value"]
                assert first["normal"]!=second["normal"],d.status.text()
                actual=second["totalReliefRangeMm"][1]/first["totalReliefRangeMm"][1]
                assert abs(actual-.27)<.003,(actual,d.status.text())
            except BaseException as exc:errors.append(exc)
            finally:
                if isinstance(d,OverlayDialog):
                    pump(app,lambda:d.future is None);d.reject()
        QTimer.singleShot(80,exercise);studio.overlay_btn.click()
        if errors:raise errors[0]
        result=Path(td)/"ready.surfasset";studio.save_path(result);pump(app,lambda:not studio.busy)
        assert asset.load(result).format_version==9
    return ["bitmap-generator-PNG-channels","metric-decal-placement","signed-height-to-normal","layer-strength-rebake","version-9-project"]

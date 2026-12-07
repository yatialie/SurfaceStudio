"""Native Qt/OpenGL integration check. Optional argument is the output screenshot."""
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from surface import asset
from surface.agent import Session
from surface.studio import EXAMPLES, STYLE, Studio, configure


def pump(app,predicate,seconds=35):
    start = time.perf_counter()
    while not predicate():
        app.processEvents()
        # Qt events are pumped explicitly above. Release the GIL while Python bakers run.
        time.sleep(.012)
        if time.perf_counter()-start > seconds: raise AssertionError("Timed out waiting for desktop operation")
    app.processEvents()


def main(screenshot=None):
    configure()
    app = QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    w = Studio(EXAMPLES/"pleated.surfasset")
    w.resize(1360,800)
    w.show()
    pump(app,lambda:w.mesh is not None and not w.busy)
    assert w.mesh.format_version==2 and w.viewport.ctx is not None
    assert w.chart_name=="sleeveUV" and len(w.mesh.triangles)==14336
    img = w.viewport.grabFramebuffer()
    colors = np.unique(np.frombuffer(img.bits(),dtype=np.uint8).reshape(-1,4)[::19],axis=0)
    assert len(colors)>45, f"Blank viewport ({len(colors)} colors)"
    center = QPoint(w.viewport.width()//2,w.viewport.height()//2)
    initial_yaw = w.viewport.yaw
    QTest.mousePress(w.viewport,Qt.MouseButton.LeftButton,pos=center)
    QTest.mouseMove(w.viewport,center+QPoint(48,12),30)
    QTest.mouseRelease(w.viewport,Qt.MouseButton.LeftButton,pos=center+QPoint(48,12))
    assert abs(w.viewport.yaw-initial_yaw)>.1, "Orbit gesture did not change the camera"
    w.viewport.reset_view()
    w.run_btn.click()
    pump(app,lambda:not w.busy)
    assert w.status.text()=="程序执行完成", w.output.toPlainText()
    assert json.loads(w.output.toPlainText())[0]["status"]=="ok"
    w.viewport.pick(QPoint(w.viewport.width()//2,w.viewport.height()//2))
    assert w.status.text().startswith("已选中原始面"),w.status.text()
    w.mode.setCurrentIndex(1)
    app.processEvents()
    QTest.mouseClick(w.canvas,Qt.MouseButton.LeftButton,pos=w.canvas.box().center().toPoint())
    assert "原始面" in w.status.text()
    weights = json.loads(w.output.toPlainText())["weights"]
    assert abs(sum(weights)-1)<1e-9
    w.mode.setCurrentIndex(0)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)/"edited.surfasset"
        w.save_path(path)
        pump(app,lambda:not w.busy)
        assert "spiralPath" in asset.load(path).records
        export = Path(directory)/"preview.glb"
        w.export_path(export)
        pump(app,lambda:not w.busy)
        assert export.read_bytes()[:4]==b"glTF"
        w.open_path(EXAMPLES/"sleeves.surfasset")
        pump(app,lambda:not w.busy)
        assert w.parts_model.rowCount()==4
        w.select_part(w.parts_model.index(2,0))
        assert not w.selection.report["annulus"]
        w.preset("section")
        w.run_btn.click()
        pump(app,lambda:not w.busy)
        assert json.loads(w.output.toPlainText())[0]["curves"][0]["closed"] is False
        w.open_path(EXAMPLES/"Mage-Silver-Dragon.surfasset")
        pump(app,lambda:not w.busy)
        assert w.mesh.format_version==3 and w.paint_name=="silverEmbroidery"
        w.select_part(w.parts_model.index(4,0));w.viewport.frame_selection()
        w.viewport.yaw=.2;w.viewport.pitch=-.4
        w.paths.setChecked(False)
        w.focus_material(w.paint_name)
        assert w.selection is not w.domain and "已定位纹样" in w.status.text()
        def pixels():
            im=w.viewport.grabFramebuffer()
            return np.frombuffer(im.bits(),dtype=np.uint8).copy().astype(int)
        colored=pixels();w.viewport.set_paint();neutral=pixels()
        assert np.count_nonzero(abs(colored-neutral)>8)>400,"Painted material missing on GPU"
        w.display_material()
        local=Session.create(w.mesh,Path(directory)/"session","Verify the desktop agent")
        w.open_session(local.folder)
        pump(app,lambda:not w.busy)
        assert w.work_mode.currentIndex()==1
        w.agent_panel.backend.setCurrentIndex(2)
        w.agent_panel.prompt.setPlainText("Check the model through the external Agent interface")
        w.agent_panel.send.click()
        pump(app,lambda:not w.busy)
        e=local.call("run_surface",{"source":"surface 1\nrecord liveCheck = topology(component(model,3)).faces"},"desktop-test")
        assert e["ok"],e
        pump(app,lambda:"liveCheck" in w.mesh.records)
        local.call("finish",{"status":"completed","message":"几何与绘图记录验证完成。"},"desktop-test")
        w.agent_panel.poll()
        assert "验证完成" in w.agent_panel.log.toPlainText()
        w.select_part(w.parts_model.index(4,0));w.viewport.frame_selection()
        w.viewport.yaw=.2;w.viewport.pitch=-.4;w.paths.setChecked(False)
        w.save_path(Path(directory)/"verified.surfasset")
        pump(app,lambda:not w.busy)
    prop=EXAMPLES/"Desk-PBR-030.surfasset"
    if prop.is_file():
        w.open_path(prop);pump(app,lambda:not w.busy)
        assert w.mesh.format_version==4 and w.paint_name=="walnut_desk_pbr"
        w.focus_material(w.paint_name);w.mode.setCurrentIndex(1);app.processEvents()
        chart=w.mesh.records[w.chart_name]["value"];uv=chart["cornerUV"][0].mean(0)
        assert w.canvas.mapping.at_uv(*uv)["face"]==int(chart["faces"][0])
        w.mode.setCurrentIndex(0);w.show_record("桌板");assert len(w.viewport.selection)==44
        w.select_part(w.parts_model.index(0,0));w.viewport.reset_view()
        w.show_record("walnut_desk_pbr");app.processEvents()
        assert w.viewport.grabFramebuffer().width()>0
    intrinsic=EXAMPLES/"Cabinet-PBR-040.surfasset"
    if intrinsic.is_file():
        w.open_path(intrinsic);pump(app,lambda:not w.busy)
        assert w.mesh.format_version==5 and w.paint_name
        chart=w.mesh.records[w.chart_name]["value"];row=int(chart["refinedRows"][0])
        w.focus_material(w.paint_name);w.mode.setCurrentIndex(1);app.processEvents()
        pick=w.canvas.mapping.at_uv(*chart["cornerUV"][row].mean(0))
        assert pick["face"]==int(chart["faces"][row])
        np.testing.assert_allclose(pick["weights"],chart["cornerBarycentric"][0].mean(0),atol=1e-7)
        w.mode.setCurrentIndex(0);app.processEvents()
    manufactured=EXAMPLES/"Espresso-PBR-050.surfasset"
    if manufactured.is_file():
        w.open_path(manufactured);pump(app,lambda:not w.busy)
        assert w.paint_name=="Espresso_4K_PBR"
        paint=w.mesh.records[w.paint_name]["value"];assert paint["decal"]=="screen-print"
        w.focus_material(w.paint_name);w.mode.setCurrentIndex(1);app.processEvents()
        chart=w.mesh.records[w.chart_name]["value"];mask=np.isin(chart["island"],chart["detailIslands"])
        row=int(np.flatnonzero(mask)[0]);xy=chart["cornerUV"][row].mean(0)
        assert w.canvas.mapping.at_uv(*xy)["face"]==int(chart["faces"][row])
        w.mode.setCurrentIndex(0);app.processEvents()
    weathered=EXAMPLES/"Espresso-Used-060.surfasset"
    if weathered.is_file():
        from surface.material_workbench import MaterialWorkbench
        w.open_path(weathered);pump(app,lambda:not w.busy)
        assert w.mesh.format_version==6 and w.paint_name=="Espresso_Workshop_Final"
        workbench=MaterialWorkbench(w);workbench.show();app.processEvents()
        assert workbench.layers.count()>=5 and workbench.sources.count()>=2
        workbench.layers.setCurrentRow(1);old=workbench.layers.currentItem().text();workbench.move(-1)
        workbench.strength.setValue(43);assert workbench.edited_layers()[0][:2]==(old,.43)
        workbench.modes.setCurrentText("当前层遮罩");app.processEvents();assert not workbench.image.pixmap().isNull()
        workbench.sources.setCurrentRow(0);workbench.modes.setCurrentText("图源");app.processEvents()
        assert not workbench.image.pixmap().isNull()
        item=workbench.layers.findItems("HighUse_Coffee_Stamp_Left",Qt.MatchFlag.MatchExactly)[0]
        workbench.layers.setCurrentItem(item)
        assert workbench.split.isEnabled()
        def accept_width():
            QApplication.activeModalWidget().accept()
            QTimer.singleShot(50,lambda:QApplication.activeModalWidget().accept())
        QTimer.singleShot(50,accept_width)
        workbench.split.click()
        assert {v["sediment"] for v in workbench.drafts.values()}=={"film","rim","grains"}
        assert all(k not in w.mesh.records for k in workbench.drafts)
        workbench.reject()
    wiped=EXAMPLES/"Espresso-Wiped-070.surfasset"
    if wiped.is_file():
        from surface.cleaning_dialog import WipeEditor
        from surface.material_workbench import MaterialWorkbench
        w.open_path(wiped);pump(app,lambda:not w.busy)
        assert w.paint_name=="Espresso_After_Wipe"
        wb=MaterialWorkbench(w)
        grain=wb.layers.findItems("AfterWipe_Coffee_Left_grains",Qt.MatchFlag.MatchExactly)[0]
        wb.layers.setCurrentItem(grain)
        assert wb.grains.currentData()=="clustered"
        wb.grains.setCurrentIndex(wb.grains.findData("stratified"))
        assert wb.drafts[grain.text()]["grainLayout"]=="stratified"
        key="AfterWipe_Tray_Cloth";spec=w.mesh.records[key]["value"]
        editor=WipeEditor(w.mesh,{k:w.mesh.records[k]["value"] for k in spec["removes"]},spec["targets"],key,spec,wb)
        editor.show();app.processEvents()
        assert len(editor.pad.faces) and len(editor.pad.path)==len(spec["wipePath"])
        editor.undo();QTest.mouseClick(editor.pad,Qt.MouseButton.LeftButton,pos=editor.pad.bounds().center().toPoint())
        editor.width.setValue(22);editor.commit()
        assert editor.result_spec["lineWidthMm"]==22 and editor.result_spec["removes"]==spec["removes"]
        assert np.allclose(editor.result_spec["wipePath"][-1],[.5,.5],atol=.012)
        assert w.mesh.records[key]["value"]["lineWidthMm"]==39
        wb.reject()
    printed=EXAMPLES/"Bottle-Printed-090.surfasset"
    if printed.is_file():
        from surface.print_ui import PrintDialog,PrintReview
        from surface.print_proof import audit
        w.open_path(printed);pump(app,lambda:not w.busy)
        assert w.paint_name=="Tide Atlas"
        w.viewport.reset_view();w.viewport.yaw=0;w.viewport.pitch=.10;w.viewport.update()
        workbench=MaterialWorkbench(w);assert workbench.print_review.isEnabled() and workbench.export.isEnabled()
        editor=PrintDialog(w,w.paint_name);editor.show();app.processEvents()
        assert editor.mode.currentIndex()==1 and editor.letters.rowCount()==34
        editor.frames.setCurrentIndex(1);editor.letters.item(0,0).setText("02");editor.capture()
        assert editor.recipe["prints"][1]["text"][0]["text"]=="02" and w.mesh.records[w.paint_name]["value"]["printRecipe"]["prints"][1]["text"][0]["text"]=="01"
        editor.reject();workbench.reject()
        with tempfile.TemporaryDirectory() as shots:
            proof=audit(w.mesh,w.paint_name,[1024,256],shots)
            review=PrintReview(w,proof,shots);review.show();app.processEvents()
            review.level.setCurrentText("256");review.frame.setCurrentIndex(1)
            assert not review.img.pixmap().isNull() and "字形" in review.info.text();review.reject()
    with tempfile.TemporaryDirectory() as review_folder:
        from PIL import Image
        reference=Path(review_folder)/"reference.png"
        Image.new("RGB",(256,160),"#75858f").save(reference)
        w.open_comparison()
        compare=w.comparison_dialog
        compare.set_reference(reference)
        compare.capture.click()
        pump(app,lambda:not w.busy)
        assert compare.current_bytes and not compare.preview.source.isNull(),compare.info.text()
        compare.close()
        w.check_current_export()
        pump(app,lambda:not w.busy)
        assert "导出检查" in w.status.text() and '"passed": true' in w.output.toPlainText()
    if screenshot:
        app.processEvents()
        assert w.grab().save(str(screenshot))
    result = {"gpu":w.gpu.text(), "sampledColors":len(colors),"uvWeightsSum":sum(weights),
              "actions":["load","draw","orbit","run","face-pick","UV-pick","save","export","isolate","section",
                         "PBR-preview","agent-prompt","external-tool","live-sync","session-reopen",
                         "reference-comparison","export-preflight"]}
    if prop.is_file():result["actions"].extend(["prop-PBR","prop-region","prop-UV-pick"])
    if intrinsic.is_file():result["actions"].extend(["intrinsic-PBR","native-barycentric-UV-pick"])
    if manufactured.is_file():result["actions"].extend(["hard-surface-PBR","printed-panel-UV-pick"])
    if weathered.is_file():result["actions"].extend(["material-library","mask-preview","layer-order","layer-opacity","version-6-project"])
    if wiped.is_file():result["actions"].extend(["split-deposit-draft","projected-cloth-path","edit-cloth-settings"])
    if printed.is_file():result["actions"].extend(["editable-print-frames","letter-table","mip-preview","print-UV-protection"])
    if (EXAMPLES/"Wall-blank-0110.surfasset").is_file():
        from tests.sample_ui_smoke import run
        sample_image=Path(screenshot).with_name("Material-Samples-Workbench.png") if screenshot else None
        result["actions"].extend(run(w,app,pump,sample_image))
    if (EXAMPLES/"Bindery-Precision-0120.surfasset").is_file():
        from tests.precision_ui_smoke import run
        result["actions"].extend(run(w,app,pump,Path(screenshot).with_name("Precision-Workbench.png") if screenshot else None))
    if (EXAMPLES/"Bindery-Layered-PBR-0130.surfasset").is_file():
        from tests.layered_ui_smoke import run
        result["actions"].extend(run(w,app,pump,screenshot))
    if (EXAMPLES/"Bindery-Aging-0140.surfasset").is_file():
        from tests.overlay_ui_smoke import run
        result["actions"].extend(run(w,app,pump,screenshot))
    w.close()
    app.processEvents()
    return result


if __name__=="__main__":
    print(json.dumps(main(sys.argv[1] if len(sys.argv)>1 else None)))

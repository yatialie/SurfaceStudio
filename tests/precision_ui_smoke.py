"""Exercise the real dimensions dialog, an over-budget preview and the PBR chart picker."""

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from surface.precision_ui import PrecisionDialog
from surface.sample_ui import SampleDialog
from surface.studio import EXAMPLES


def run(studio,app,pump,image=None):
    studio.open_path(EXAMPLES/"Bindery-Precision-0120.surfasset")
    pump(app,lambda:not studio.busy)
    assert studio.paint_name=="Bindery PBR"
    errors=[]
    def drive():
        d=QApplication.activeModalWidget()
        try:
            assert isinstance(d,PrecisionDialog)
            pump(app,lambda:d.future is None and d.table.rowCount()>0)
            assert all(d.table.item(i,6).text()=="达标" for i in range(d.table.rowCount()))
            assert {d.table.item(i,1).text() for i in range(d.table.rowCount())}=={"1","2","3"}
            if image:assert d.grab().save(str(image))
            index=next(i for i in range(d.scope.count()) if d.scope.itemText(i)=="选区  ·  Gauge I")
            d.scope.setCurrentIndex(index)
            d.display_unit.setCurrentIndex(d.display_unit.findData("cm"))
            assert "X  10" in d.extent.text()
            d.cap.setCurrentIndex(d.cap.findData(1024))
            d.plan(True)
            pump(app,lambda:d.future is None)
            assert "不足" in d.status.text() and d.output.text() not in studio.mesh.records
            d.cap.setCurrentIndex(d.cap.findData(4096))
            d.plan(True)
            pump(app,lambda:d.future is None)
            assert studio.chart_name==d.output.text() and "已生成" in d.status.text()
        except BaseException as e:
            errors.append(e)
        finally:
            if isinstance(d,PrecisionDialog):
                pump(app,lambda:d.future is None)
                d.reject()
    QTimer.singleShot(80,drive)
    studio.precision_btn.click()
    if errors:raise errors[0]
    d=SampleDialog(studio)
    assert d.atlas_choice.currentData()==studio.chart_name and not d.res.isEnabled()
    d.reject()
    studio.dirty=False  # Only this in-memory fixture was edited.
    return ["physical-size","component-tiers","under-budget-preview","metric-UV-commit","metric-PBR-chart-picker"]

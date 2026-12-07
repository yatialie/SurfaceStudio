from pathlib import Path
import struct
from PySide6.QtCore import QBuffer, QIODevice
from PySide6.QtWidgets import QApplication
from surface.studio import logo

app = QApplication([])
ico = logo()
images = []
for size in (16,32,48,64):
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    ico.pixmap(size,size).save(buffer,"PNG")
    images.append((size,bytes(buffer.data())))
offset = 6+16*len(images)
parts = [struct.pack("<HHH",0,1,len(images))]
for size,payload in images:
    parts.append(struct.pack("<BBBBHHII",size,size,0,0,1,32,len(payload),offset))
    offset += len(payload)
(Path(__file__).parent/"studio.ico").write_bytes(b"".join(parts+[raw for _,raw in images]))

# 第三方署名和许可

项目 [MIT 许可证](LICENSE)适用于 Surface Studio 原创代码和文档。以下第三方组件及示例资产继续适用各自的许可证。

## Windows 包里的运行库

- Windows 包动态加载 Qt、PySide6 和 Shiboken6（Qt for Python），公开发行为 LGPL 第 3 版。你可以修改这些库、替换 `_internal/PySide6` 和 `_internal/shiboken6` 内相应的兼容动态库，并为调试修改执行逆向工程。许可证随包放在 `THIRD-PARTY/Qt`。 [LGPL 3.0](https://github.com/yatialie/SurfaceStudio/blob/v0.14.0/packaging/licenses/LGPL-3.0-only.txt) · [GPL 3.0](https://github.com/yatialie/SurfaceStudio/blob/v0.14.0/packaging/licenses/GPL-3.0-only.txt)
- 0.14.0 发布包使用 Qt 6.12.0 和 Qt for Python 6.12.0，来自官方 PySide6-Essentials 和 shiboken6 wheels。 [Qt 6.12.0 源码（含 Qt Base、Qt SVG 和 Qt Image Formats）](https://download.qt.io/official_releases/qt/6.12/6.12.0/single/qt-everywhere-src-6.12.0.tar.xz) · [Qt for Python 6.12.0 源码（含 PySide 和 Shiboken）](https://download.qt.io/official_releases/QtForPython/pyside6/PySide6-6.12.0-src/pyside-setup-everywhere-src-6.12.0.tar.xz)
- Qt 包内供软件渲染使用的 llvmpipe 来自 Mesa 11.2.2 和 LLVM 3.6.2，许可文本随包放在 `THIRD-PARTY/llvmpipe`。 [Mesa 源码](https://archive.mesa3d.org/older-versions/11.x/11.2.2/mesa-11.2.2.tar.xz) · [LLVM 源码](https://github.com/llvm/llvm-project/tree/llvmorg-3.6.2/llvm)
- MikkTSpace 为 zlib 许可证，许可原文在 `.c` 和 `.h` 开头。 [MikkTSpace 来源和编译方法](https://github.com/yatialie/SurfaceStudio/blob/v0.14.0/surface/native/README.md)
- Python、ufbx、PyInstaller 及其他运行库对应版本与随附许可见 Windows ZIP 内 `THIRD-PARTY/`。 [ufbx 许可证](https://github.com/yatialie/SurfaceStudio/blob/v0.14.0/packaging/ufbx-LICENSE.txt)

## 示例模型和图源

| 资产 | 作者、来源与许可证 |
| --- | --- |
| 书桌和咖啡机几何 | Scopia 与 Space Mushrooms，CC BY 3.0。 [书桌署名](examples/Desk-CREDIT.md) · [咖啡机署名](examples/Espresso-CREDIT.txt) |
| 抽屉柜几何 | Vladoffsky，CC0。 [署名](examples/Cabinet-CREDIT.txt) |
| 潮汐水瓶几何 | Microsoft，经 Khronos 样本库分发，CC0。 [署名与修改说明](examples/Bottle-CREDIT.txt) |
| 法师示例几何 | Kay Lousberg，CC0。 [KayKit 许可证](examples/KayKit-LICENSE.txt) |
| Seed-san 示例几何 | VirtualCast, Inc.，VRM Public License 1.0。 [署名、改动与许可](examples/Seed-san-CREDIT.txt) |
| 装帧工作室材质图源 | ambientCG 的 Wood096 及 PaintedPlaster017，CC0。 [木材](https://ambientcg.com/a/Wood096) · [抹灰](https://ambientcg.com/a/PaintedPlaster017) · [ambientCG 许可](https://docs.ambientcg.com/license/) |
| 教室墙面材质样本 | 软件项目生成的概念图，以及 ambientCG 抹灰扫描，后者为 CC0。 [来源与实物尺寸说明](examples/material-samples/来源.txt) |

# 手臂长度参照

软件随附三个角色的长度比值。比例文件位于源码 surface/arm_references.json。数据表只包含测量值、源文件哈希和用于测量的手部顶点数。KayKit Mage 和 Seed-san 均不在参照表内。

| 参照 | 肩到肘占总臂长 | 肩到腕占总臂长 | 原始模型 |
|---|---:|---:|---|
| Cesium Man | 0.400529 | 0.711328 | [Cesium，经 Khronos 样本库分发](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/e124e8d8d7330a5372bc2b4d00d39a4a9d7997ea/Models/CesiumMan) |
| Samba Dancing | 0.351700 | 0.706092 | [three.js 测试资产](https://github.com/mrdoob/three.js/blob/2d80cc8ae094aa1f397ca25b8f4cd1cc048c5051/examples/models/fbx/Samba%20Dancing.fbx) |
| RobotExpressive | 0.235052 | 0.724330 | [Tomás Laulhé / Quaternius，Don McCurdy 转换](https://github.com/mrdoob/three.js/tree/2d80cc8ae094aa1f397ca25b8f4cd1cc048c5051/examples/models/gltf/RobotExpressive) |

总臂长取上臂骨长、前臂骨长与腕至手端长度之和。最后一项使用手骨或其指骨控制的表面顶点到腕的距离的第 99 百分位数。每个资产的具体骨映射、单位处理、绑定空间及读取方法见 tests/reference_ratios.py 和 tests/rig_mesh.py。该量是手端长度的几何代理。三种角色在手部体积、关节命名和比例上有差异，其中机器人前臂特别长。

将已测肩部站位设为 S、手端站位设为 T，参照的肘比例设为 f，候选肘站位为 S + f × (T − S)。弯曲手臂可提供带方向的中心线，使用线上的距离。工作台输出各条预测和离散程度。测试角色的作者骨架仅进入事后评分。

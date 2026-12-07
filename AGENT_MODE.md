# 表面工坊 0.14.0 · Agent 模式

generate_pbr_overlay 本地生成可复用的实际 PBR 位图，选择 kind、size_mm、pixels、seed 和可选 text、depth_mm。也可通过 register_texture_source 登记对齐的自有贴图，height_range_mm 明确黑白对应的物理高度。用 place_pbr_overlay 指定命名面集、投射中心和方向、图层不透明度及 height_gain，再使用 bake_material_stack 按顺序合成。export_texture_set 导出最终底色、粗糙度、金属度、清漆、法线、增量高度、总高度及重放源。

`bake_solid_timber` 接受可选的 pbrLayers。传空对象或按 color、pores、surface 和 coat 指定参数，即可生成分层 PBR；source 可省略，也可用作独立木色。pores.map、surface.map 与 coat.map 分别引用已登记的高度、裸木粗糙度和漆面粗糙度图源；coat.coverage 是覆盖蒙版。使用 preview_material_object 的 clearcoat 和 coatRoughness 模式检查清漆。inspect_material_project 会返回已有分层木材的设置。

## 尺寸与分级精度

`inspect_texel_density` 返回毫米外形尺寸及逐表面的最低、面积加权平均像素/米。传入 chart 检查现有图集，省略 chart 则试算新分配。`build_metric_atlas` 接受新记录名及 precision 策略，整模有默认等级，groups、components、regions 可分别指定局部等级，rates 依次为一、二、三级。默认值为 4096、2048、1024 像素/米。生成后向 `bake_sample_material` 提供 chart 名称，也可在烘焙时直接指定 precision。单位未知的几何可用桌面「尺寸与精度」或 CLI 的 precision calibrate 先做校准副本。

## 可移植的材质样本

1. 用 agent add-image 或 attach_art 登记参考图。register_material_sample 接受图片 ID、左上起顺时针的四个归一化角点、size_mm 宽高以及 preset。zones 里的 role 可用 wear、shadow、highlight、protect、intact，每个区域使用原照片的归一化多边形。maps 可关联与照片对齐的 PBR 通道。inspect_material_project 列出工程中的样本。
2. 用 review_material_sample 或 capture_unreal_material 生成粗糙度候选对照图。两个工具都接受 revision。choose_material_trial 使用返回的 review ID 和已试过的 roughness 写回参数；更新过的样本需要重新比对。手工调整可用 tune_material_sample。
3. 用 bake_sample_material 把一组有顺序的 bindings 烘焙到模型。region 可取命名表面或 *。u_axis、v_axis 定义材质方向，phase_mm 与 seed 定义纹理相位。height_band_mm 和 height_axis 划出基于实物单位的墙裙。wear_positions 是受选表面／高度区间内的相对坐标。mode=detail 在保留底层金属度的情况下叠加细纹。已有底图由 base 指定。verify_prop、check_model_export、export_glb、export_texture_set 处理实际烘焙输出。
4. export_material_sample 将独立样本写到会话 exports，import_material_sample 从 inbox 读取。主机也可运行 surf.exe agent import-sample 会话目录 样本.surfsample --name 记录名。新模型使用自己的区域、方向和高度进行绑定。

UE 连接可在桌面设置，也可通过 SURFACE_UNREAL_MCP 和 SURFACE_UNREAL_PROJECT 指定本机服务端与项目。已有 UE MCP 的端口、传输方式可通过其 UE_MCP_PORT、UE_MCP_TRANSPORT 等配置提供。capture_unreal_material 省略 camera 时在受控测试架上渲染实际样本。提供 camera、size 和 quad 时读取已打开关卡里的相机并复核该区域。compare_material_capture 也接受事先登记的截图。返回的 ΔE76 是两个区域的中位显示颜色差，fineContrast 是蒙版内局部亮度细节的平均偏差。选择候选由调用方或美术确认。

精确文字与环绕图案使用 `bake_registered_print(name,recipe)`。先从几何确认面集、物理尺度、朝上方向与观察正面，再提交确定的字稿、各行位置和可选美术图源。平面对齐支持原边号、面内锚点或另一零件的中心线。圆柱的正面位于母版正中，系统自动选取避开文字的背侧切口。`inspect_print_mips` 返回各级底色、字形与接缝读数。`verify_prop` 检查目标级别，然后可导出 GLB 及可从原白模离线重放的贴图包。完整可编写样例见 examples/Bottle-090.json。

使用 bake_solid_timber 把有名字的面集绑定到模型空间木料，使用 inspect_timber_seams 回查各缩小级别与误差最高的边。支持导出带显式切线的 GLB 和完整木材通道包。详见 README 的实木配方示例。

## 可复用的沉积与擦拭工具

选择已登记覆盖图源的 stain 或 mineral 图层，调用 `split_dried_deposit(template,prefix,rim_mm,grain_mm)`。返回三个图层名，将它们放在原模板所在的位置。它们共用定位和种子，可单独调节底色、粗糙度、附加高度及透明度。颗粒层的 `grain_layout` 可由 `tune_material_layer` 设置为 `clustered` 或 `stratified`。

`set_wipe_pass` 接受目标面集、模型空间朝外和朝上方向、归一化路径点、布宽和纤维尺度（毫米）、接触和抛光强度、种子及 affects 数组。每个数组元素含 layer 与 fraction。把擦拭放在被清除的层之后，可清除污渍、水垢和油膜。指定不同的强度能让一次擦拭留下不同程度的残留。调用 verify_prop 后读取 layerStats 中的 removedAreaMm2，按透明度折算为等效面积；还可开关该擦拭层重烘焙，对照同一区域的遮罩。

## 生成、编辑和交付写实贴图

1. 用 plan_prop_output 选择 weathered，然后用 inspect_material_project 找到干净 PBR、基材配方、可复用图源和部件面集。
2. generate_texture_source 接受用途、物理宽度和图像简报。桌面 Codex 走本机登录的图像生成，Responses 连接走 image_generation。MCP 可使用本机 Codex 或传 execution=host 将生成交给外部宿主。返回的任务 ID、实际图片、提示词和哈希与工程关联。图源可用 view_texture_source 检查，已有贴图也可用 register_texture_source 登记。
3. 用 set_material_layer 建立有序图层。可选裸钢纹理、凸边掉漆、下方滴痕、管接头水垢、定向划痕及局部接触抛光。targets 指定作用域，refs 提供空间参照，finishes 可只选面漆或裸金属。tune_material_layer 修改强度、尺度或启用状态。以 mask_from 限制嵌套损伤。
4. bake_material_stack 接收干净输入与从底到顶的层序。用 preview_material_object 看整机前后对照、部件近景及遮罩，用 verify_prop 查越界、无实际贡献的启用层及 AO 范围。调整后从同一个干净输入重烘焙。
5. 用 export_glb 和 export_texture_set 分别交付模型与贴图套装，接着调用 finish。回执包含两个文件的哈希。CLI 的 agent generate-texture 也可以独立执行图像任务；texture-source 可以导入现有对齐 PBR 通道。

机器和工具使用 bake_hard_surface 声明默认配方与逐零件配方。裸金属、涂层、硬塑料及橡胶可分别指定颜色、粗糙度和毫米级表面纹理。无标记时可直接烘焙基础 PBR。面板标记先由 place_panel_print 取得遮挡及覆盖证据，再用 unwrap_prop 将其作为 course 分配预算。draw_brush 返回的图案 ID 可直接送入 bake_hard_surface。verify_prop 会报告印花在目标 mip 的笔画重合度。

道具任务可先用 plan_prop_output 声明基础或含装饰交付。对已观察到的抽屉与把手，用 bind_prop_part 的 parent 指定归属。通过原始表面核实要点后，unwrap_prop 可接收 course 或 priority_region，以及 target_size、feature_mm、min_texels。verify_prop 会报告纹素预算，并对真实烘焙的装饰蒙版测量目标级别下的两条金边。

无装饰路径时仍可调用 paint_prop_base、verify_prop 和 export_glb 完成整模基础 PBR。有有效路径时可使用 decorate_prop 复用已存基础材质配方。若柜面与独立圆边物理相接，可用 trace_prop_edge 的 contact 选项检验整条带宽。实际交付记录含文件名、SHA-256 及 base／decorated。请求装饰而仅交付基础材质时会话标为 partial。

在窗口顶部切换「Agent 模式」。可从「示例 → 书桌 · 匿名白模」开始，直接发送预填的任务。可以用「素材」提供参考图。模型自行选择部件、测量方法、路径、纹样和材质参数。几何和图像运算在工作台执行，过程中会逐步刷新模型和工具记录。

## 模型连接

| 入口 | 运行方式 |
|---|---|
| 本机 Codex | 使用已登录的 Codex CLI，通过 app-server 的动态工具调用工作台。使用当前登录账户的模型额度。可留空模型名称，或填入该账户可用的模型。首次使用本机 CLI 时可通过 codex login 登录。可用 SURFACE_CODEX_EXECUTABLE 指定安装路径 |
| OpenAI Responses API | 从 OPENAI_API_KEY 读取用户配置。允许模型发起函数调用和原生图像生成，生成的 PNG 自动登记到会话。可用 SURFACE_OPENAI_MODEL 或界面上的模型名称选择模型。本机实测使用 Codex 登录；API 交互另有模拟传输回归 |
| 外部 Agent / MCP | 在外部模式发送任务，点击「连接」复制本会话的 MCP 服务器配置。任意支持该协议的宿主均可执行相同的工具。CLI 的 agent call 也可以直接提交结构化调用 |

几何编辑器可以离线运行。需要云模型的模式会把任务和它请求的工具观测发送给模型。算法返回原始面号、重心权重、单位、测量值或具体失败原因。模型可以修正假设、请求用户给一个参考点、再次绘制。「选点」按钮可以把用户点中的面中心或 UV 对应的精确表面地址加入下一轮输入。

## 可调用的能力

- 读取模型、分量范围和面积加权的几何样本；按给定方向测量截面周长、嵌套和中心；对局部点集做球面拟合，并返回残差。
- 运行 .surf 程序。用 mark_landmark 分别保存关节候选、证据、不确定范围与投影到表面的地址。
- trace_band 接受模型选择的分量、方向或弯曲中心线、支撑区和实际绘制区。程序使用连续站位和曲面上的物理角度求解一圈。提供 terminal_landmark 时，终点必须满足记录的不确定性或明确给出的留量。多解、截面开口或覆盖不足会返回诊断。
- 使用模型生成的 PNG、用户给出的图案，或通过 draw_brush 直接执行模型设计的归一化线条与填充。request_art 表示向宿主索取素材，实际绘制由 paint_surface 完成。
- paint_surface 烘焙 sRGB 底色、布料与绣纹的金属度/粗糙度、可选隆起法线，并留存透明原图和墨迹蒙版。base_region 可指定整块底布的面集，银龙墨迹独立限制在绘制区内。verify_paint 按真实表面积检查整幅墨迹。export_glb 将指定材质层及其图像嵌入完整模型或选区。多个绘制方案可以保存在同一工程，导出时选择一套母版。

### 肩、肘和覆盖范围

Agent 先指出左右、肩枢轴、实际手端以及各自的依据。compare_arm_references 使用这些输入，分别返回三个外部角色的肘腕站位预测、参照中值、误差范围及跨界三角形。中央范围使用样本绝对中位差和端点误差传播；all_examples 包含全部三种参照。两者都是造型假设。临近衣领或袖口时，可使用记录的面集 region 缩小查询范围。[比例来源和测量定义](REFERENCE_SOURCES.md)

手掌、手指、手套和道具有时分成不同网格。inspect_hand_reach 沿 Agent 选择的直臂方向，以多种半径检查所有构件上的远端点，并与对侧的镜像几何对照。只有几何配对和半径稳定性共同支持时，比例工具才会据此修正手端；同时保存原候选和见证顶点。对于非对称造型，Agent 可用 tip_policy=provided 记录保留原候选的理由。弯臂沿用户或模型提供的中心线测量。

trace_from_plan 可以锁定起点与肩部候选的距离、肘部近侧界和最小轴向覆盖。maximize_extent 依次试算有限个合法窗口，优先选取跨度最大的候选。模型仍可显式给定范围。中心线和全宽墨迹都要回查原始面，与声明的肘区交界的三角形单列为过渡区域。参照检查只能检验方案的一致性，解剖位置需要独立的作者资料评估。

### 沿纵缝两侧完成一周

截面上有一条纵缝时，截线仍会在两个不同的边号上终止。对可定向单一圆盘，open_seam 会检查是否恰有两条独立、反向、空间逐边重合的纵边链，并核对每个中间截面。随后在原有表面内部追踪一条开放的螺旋，从一边开始，沿同一片面走到另一边或其内侧。需要时可用 reverse_allowed 允许反向绕行以达到完整角度。解释器会检查相邻线段的原始边号或顶点号，并独立数圈。未匹配的裂隙、三岔边和多层歧义会返回诊断。开放母版的纹理边界采用钳制采样。

## 会话和重试

桌面会话保存到用户应用数据目录，点击「目录」可打开。新会话的 session.json 是当前指针，events/ 存放逐次工具调用和响应，revisions/ 只在资产发生改变时写入版本。重复的 request ID 会重放已经提交的结果。失败的工具调用保留诊断；半成品记录不会覆盖上一版网格。停止任务后可以继续提问。「会话」可以打开先前的 session.json。

    surf.exe agent new examples\Mage-blank.surfasset my-session --task "检查角色并提出左臂候选"
    surf.exe agent run my-session --backend codex
    surf.exe agent state my-session
    SurfaceStudio.exe --agent-session my-session

外部宿主可以用自己的模型进行下一轮，也可以登记模型实际生成的文件。

    surf.exe agent followup my-session "继续完成左上臂纹样"
    surf.exe agent add-image my-session examples\brushes\silver-dragon.png --description "透明银龙图案"
    surf.exe agent tools my-session
    surf.exe agent call my-session inspect_mesh --args arguments.json
    surf.exe agent mcp my-session

arguments.json 对 inspect_mesh 可写为 {"limit":12}。更复杂的调用可在工具说明中查看 JSON Schema。新会话与源码测试使用同一套解释器和文件格式。

## 结果文件

带绘图的 .surfasset 使用容器版本 3，语言仍为 Surface 1，几何列布局不变。工程内含图集、素材、底色、金属度/粗糙度、墨迹蒙版、可选法线，以及几何和图集绑定校验。版本 1 和 2 的资产可继续导入。

    surf.exe export examples\Mage-Silver-Dragon.surfasset mage.glb --paint silverEmbroidery

示例角色由 Kay Lousberg 以 CC0 发布。示例银龙使用本轮内置 ImageGen 生成，原始提示保存在 examples/brushes/art-prompt.txt 中。[KayKit 原始资产](https://github.com/KayKit-Game-Assets/KayKit-Character-Pack-Adventures-1.0/tree/672074b73ba276876a19e8816ecdc5241817ab47) · [Codex app-server 接口](https://developers.openai.com/codex/app-server)
## 场景道具工作流

从「示例 → 书桌 · 匿名白模」打开项目，使用本机 Codex 的 Agent 模式可跑完整流程。检验时只给后端匿名资产和自然语言目标。每次几何查询、选区、绘制和输出均在会话中有原始记录。

1. 用 `inspect_prop` 查看分量和面片的面积、法线与包围盒，用 `bind_prop_part` 逐实例保存判断。选择 `select_facing` 可指定抽屉前饰面。
2. 用 `trace_prop_edge` 提交方向、宽度和长度。解释器返回三条真实截线及倒角弧长。
3. 用 `unwrap_prop` 生成全物体 UV。给出 course 和 boost 可把更多纹素分配给图案经过的岛。
4. 用 `draw_brush` 绘制可重复单元。把返回的 art ID 交给 `paint_prop`，指定木纹轴、黄铜等图层。接着使用 `verify_prop`、`view_material` 和 `export_glb`。

## 制作中比对参考图

通过桌面的「素材」、命令行 `agent add-image` 或 `attach_art` 把参考图加入会话。从 `texture_catalog` 读取对应的图像 ID。此后可随时对比白模、当前材质、单独通道，或通过 `revision` 读取某个保存过的版本。对比会写入工具日志并回传实际 PNG，保持网格和材质记录原样。桌面 Agent 侧栏的「对比结果」可以打开最近一张图。

    {"reference":"由 texture_catalog 返回的图像 ID","layout":"overlay","eye":[1,0.5,1.8],"up":[0,1,0],"projection":"perspective","fov":38,"opacity":0.55}

选择 `paint` 使用已烘焙材质。可用 `region` 取景，也可加 `isolate:true` 单独看该面集。使用 `zoom` 或 `offset:[x,y]` 调整对齐，正数把模型向右或向下移。透视图已知相机位置时，可用 `camera_position` 传入模型坐标。局部照片用 `crop:[left,top,right,bottom]` 指定 0–1 范围内的裁切。

并排、叠加与轮廓差异分别使用 `side_by_side`、`overlay` 和 `silhouette`。透明底参考图才有轮廓交并比，分数衡量当前取景与位置的重合程度。普通照片仍可并排查看细节。出成品前可调用 `check_model_export`，传入 `{"paint":"材质名"}` 就能预查这一套 GLB。实际导出使用同一套检查。


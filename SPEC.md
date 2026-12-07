# Surface 1 至 5 参考规范

## 0.14 独立位图叠加

容器版本 9 支持带 totalRelief 的旧化成品和独立清漆源通道。读取端兼容版本 1–9。`.surfoverlay` 为独立 ZIP，包含 overlay.json、物理宽度、黑白高度的毫米标定、每个 PNG 的 SHA-256 和通道图像。素材与模型几何解耦。

material-layer/1 的 bitmap 效果使用有限投射、源不透明度和可选的高度倍率。底色解码至线性空间；滤波时先乘不透明度，采样完成后再参与合成，以避免透明边缘漏色。不同投射面代表同一层时以较大覆盖值取样。高度按有符号毫米累加，最终着色法线把物理高度梯度换算到模型的 MikkTSpace 切线坐标再与底材合成。总高度与旧化增量分别编码为 16 位线性 PNG。几何、贴图坐标和干净底材都可复用，预览机位的更改不影响新叠加包在同一几何上的重放。

## 0.13 木料与清漆

含清漆贴图的工程使用容器版本 8，读取端支持版本 1–8。分层木料配方的 pbrLayers 包含 color、pores、surface 和 coat。四组参数、各自的随机种子及所选的图源通道参与配方校验。色素、体积孔隙和涂层共用物体坐标中的木料基准。纹素覆盖区的四个采样点用于线性颜色及数据滤波，高度的局部梯度投影至 MikkTSpace 切线和副切线，生成基础法线。强度和膜面粗糙度编码至独立线性贴图的 R 和 G。没有覆盖的其他面使用基底原有清漆或零强度。透明涂层采用独立镜面波瓣并衰减底层，涂层使用几何法线。

桌面主视口对底色使用硬件 sRGB 解码并在线性空间滤波，ORM、清漆和法线使用数据纹理。固定灯位采用 GGX、相关 Smith 遮蔽与 Schlick 菲涅耳，配以近似环境填充，最后做色调映射和显示编码。导出使用 [glTF 清漆扩展](https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_materials_clearcoat)。

## 0.12 实物尺寸与采样密度

分级图集沿用 surface-atlas/2 的三角面、角 UV 及岛数据，precision 属性保存整模等级、三级目标像素/米、分组与选区覆盖、图集上限和像素边距。图集在等级边界断开。每个岛依其投影 Jacobian 的最小奇异值分配尺度，打包时保留像素中心见证与边距，测量时使用与 GLB 相同的单精度 UV。达标容差为目标值的千分之一。旧图集可用同一算法测量，使用旧配方烘焙时保留原有采样行为。新采样依据 UV 到实物再到源图的局部导数选择过滤级别。

毫米、厘米和米统一换算后测量。尺寸校准以声明的单位或参考实长为依据，对几何做等比标定。源照片有效像素与校正后像素各自除以毫米尺寸，取较低可用值单列在样本报告中。源图密度反映采样上限，最终辨识能力还取决于原图内容、视距及运行时 mip。

## 0.11 材质样本

material-sample/1 将来源照片的透视四边形校正为具有宽、高毫米尺寸的矩形。坐标归一化至原图宽高，原点在左上。reference 为校正后的 sRGB 图。zones 为单通道索引，0 完好、1 磨损、2 阴影、3 反光、4 保护。后画的标记覆盖前者。可提供同尺寸的 roughness、metallic、height 和 OpenGL normal 通道。样本摘要记录原图哈希、原始有效像素、几何尺寸、输入来源及参数。独立 .surfsample 是含 sample.json 和经 SHA-256 校验的 PNG 的 ZIP。含样本的 .surfasset 使用容器版本 7，读入支持版本 1 至 7。

sampleRecipe 定义图集、可选基底和按顺序复合的 bindings。高度区间按点的物理位置与单位轴的点积定义，包含下界，平直交界处不包含上界。表层铺设采用物体坐标中的箱式投影与镜像重复。placed 使用独立的标记磨损中心，repeat 随图块重复；detail 以样本平均值为基准合成颜色和粗糙度变化，并在模型切线空间合成法线。采样签名覆盖配方、图集、各源样本、基底贴图和区域实际面号。导出会检查依赖是否过期。

surface-sample-pbr/1 输出 BaseColor、ORM、NormalGL、NormalDX 及可重放的输入材料。ORM 依次使用红色环境遮蔽、绿色粗糙度、蓝色金属度。重新烘焙会核对通道哈希。相同几何上的原有基底与指定的已有图集可由原工程提供；跨几何复用以独立样本重新绑定。

## 0.9 注册印刷配方

`print_project(name,recipe,model)` 在 Surface 5 程序的同一事务中保存输入字稿、UV 与输出。桌面、CLI 的 `print-bake` 和 Agent 的 `bake_registered_print` 使用同一实现。示例配方见 examples/Bottle-090.json。图源和栅格字稿沿用容器版本 6。

配方包含 1 至 32 个有独立名称的 prints，resolution 为 128–4096，targetSize 指定验收贴图边长。featureMm、minTexels 定义局部细节要求。protect 控制是否重排受保护的表面。默认可使用中性涂层，也可传 finishes、default、bindings 指定各零件的工业材质。每个域的文字从母版左上角度量，xMm、topMm 给出可见墨迹边界的水平对齐位置及顶边。sizeMm 控制字体 em 尺寸，strokeMm 控制附加笔画半径。font 支持 sans、bold、serif、mono。albedo 图源支持透明度，排版后保存栅格母版，重放不依赖联网生图或重新寻找字体。

平面需要 part、outward、up、sizeMm。兼容 placement 相对位置，也可用 registration.x／y，ref 可取相应方向的 left、right、top、bottom、center、edge、point 或 region。edge 传原始边 id，point 传 face 与三项 weights，region 传 name。at 指印框自身对齐的边或中线。offsetMm 向右或向上为正。例：x 按参考按钮中心，y 为框顶距面板顶向下 12 毫米，可写成 {"x":{"ref":"region","name":"Button","at":"center"},"y":{"ref":"top","at":"top","offsetMm":-12}}。印框完全覆盖且从外侧无遮挡时才接受。

圆柱需要 part、originMm、up、front、radiusMm、bottomMm、heightMm。母版横向跨度等于圆周长，左端与右端都在背面，正面位于中点。从外侧看文字向右为正。protectMm 是横向保护区的毫米区间，允许跨过母版左右边界。环形材料在圆周方向周期取样。seamDegrees 可指定从背面的角度，否则综合保护框命中数和到背面的角距离选切口；必要时仅细分渲染三角形，保留原面重心地址。多个印刷域可以使用不同部件，受保护域重叠或本身折叠时报告错误。

print-audit 的字形重合度比较滤波后的实际文字遮罩与原字稿。当底色已知时另从最终底色与墨色独立识别笔画。每级还检查颜色误差、环印接头及共享平滑边上的反光／法线误差。整体通过按目标尺寸判定。可指定 --glb 校验实际 GLB 的节点几何、原始面、float32 UV、切线和内嵌通道，再对导出的坐标与底色测量。受保护检查只覆盖指定、可见或可寻址的印刷域，完整字稿可读性仍须在实际游戏镜头下复核。

## Surface 5 和第六版材质容器

`dried_deposit(template,rim_mm,grain_mm)` 从已经校准物理宽度、含有覆盖图的沉积模板生成 .film、.rim、.grains 三个图层。薄膜使用局部浓度，干边使用湿区边界的有符号距离，颗粒以尺寸和种子决定。颗粒分布支持 clustered（允许疏密簇集）和 stratified（分格散布）。烘焙时保留图源、毫米尺度和原面定位。

`wipe_pass({…})` 生成有序的擦拭图层。targets 为面集名，normal 和 up 为模型坐标向量。path 在面集沿这两个方向确定的投影包围盒中使用 [0,1] 坐标，原点在左下角。width_mm 是布宽，fiber_mm 是横向纤维尺度，pressure 和 sheen 取 [0,1]，seed 为非负整数。removes 是“先前图层名 → 清除率”的对象。对直接命名的源遮罩，保留率为各次擦拭的 (1 − 接触遮罩 × 清除率) 之积。依赖源遮罩的子层仍受其父层裁切。protect_print 默认开启。着色器重新合成颜色、金属度、粗糙度和相对高度，再求切线法线。沿模型表面取样后才写入 UV 图集。关闭擦拭层可从原始基材重建。以下片段假定工程已有 depositTemplate、panel 和 clean 记录。

    surface 5
    let d = dried_deposit(saved("depositTemplate"),0.9,0.5)
    record film = d.film
    record rim = d.rim
    record grains = d.grains
    record cloth = wipe_pass({"targets":["panel"],"removes":{"film":0.95,"rim":0.65,"grains":0.3},"normal":[0,1,0],"up":[0,0,-1],"path":[[0.1,0.3],[0.5,0.55],[0.9,0.6]],"width_mm":30,"seed":7})
    record used = material_stack("clean",["film","rim","grains","cloth"],0,12,16,model)

`material_layer({...})` 接受带引号键名的选项字典。targets、refs、exclude 使用原面集记录名，finishes 可限制干净基材的具体面漆。period、radius、width_mm 和 relief 均以毫米计。effect 可选 finish、stain、mineral、oil、chip、scratch 或 polish。distribution 可选整个面集、凸边或内角距离、几何环境遮蔽、参考零件附近及正下方。mapping=stamp 将一个有限范围的图像盖到参考零件下方。mask_from 使子层裁在前序层的真实遮罩内。edge_hardness 调节漆膜剥落前缘。默认保留已有印花。金属度 -1 表示保留底材值。

`material_stack(cleanPaint, [layerNames], aoRadiusMm, probeSpacingMm, directionCount, model)` 从干净的全模 PBR 重算命名图层。AO 使用原始三角形上的重心探针和有限长度的余弦加权射线，探针密度及角度数可以调节。高度和切线法线通过图集局部雅可比关联。输出高度是相对干净材质的附加高度，16 位数值的毫米范围写入 manifest。烘焙器在每座岛独立延拓图像边界。

`texture-source/1` 内嵌真实生成或导入的 PNG。可容纳 sRGB 底色、线性遮罩、粗糙度、金属度、环境遮蔽、标量高度及 OpenGL 切线法线。输入通道须对齐并具有相同尺寸。图源按对象坐标和物理尺度投射，三向混合，在镜像重复处校正法线方向。单张底色图不能确定被摄材料的真实金属度和粗糙度，这些值由导入通道或明确配方给定。

版本 6 将图源与图层遮罩保存到以 SHA-256 命名的 media 条目，加载时校验字节长度、哈希及图像尺寸。weathered 材质另存干净层、排序后的图层名、输入摘要、AO 与有符号附加高度的参数。源图、区域或配方修改后需重烘焙再导出。GLB 的 occlusionTexture 引用 ORM 的红通道。独立纹理包可由 `replay-textures` 在匹配的干净原始资产上重建，使用内嵌图源、原面地址和配方；生成服务只在需要新素材时调用。

## Surface 4 工业硬表面

`finish_recipe(name, family, color, roughness, texture, scaleMm, reliefMm, axis)` 声明一种不透明表面。metal 产生裸金属，coating、polymer、rubber 产生介电表面。color 使用六位 sRGB。smooth、brushed、pebbled 控制空间纹理，方向和尺度参与底色、标量粗糙度及切线法线图的生成。定向拉丝烘焙到贴图。GLB 使用标准 metallic-roughness 材质。

`panel_print(model, region, outward, vertical, placement, widthMm, heightMm)` 接受原面集、平面朝向和向上方向。placement 是候选面片包围框中的二维分数。算子按投影面积考虑近共面的候选，验证印框覆盖、几何缺口和前方投影遮挡；平面误差容差为 0.03 mm。结果保留毫米印框、局部轴和原面号。它也可作为 sampling_request 的支撑域。

`texel_atlas(model, size, gutter)` 可再接 sampling_request 和相对密度倍率。为每个岛选取内切圆最大的三角形。若其像素内切半径不足 0.72，预留相位调整空间，使其内心落在纹素中心。导出 float32 UV 精度下复核每座岛的实际采样见证。每座岛仍需足够的分辨率才能表现岛内细节。已有 Surface 3 图集算子保留原有装箱行为，以便重放旧工程。

`bake_finishes(atlasName, panelName, partName, palette, defaultName, bindings, artwork, up, front, inkRoughness, model)` 为完整模型生成底色、金属度／粗糙度和法线图。bindings 中的每项由零件记录名和配方名组成。只烘焙基础材质时，panelName、partName 和 artwork 传入 null。`export_node(region, false)` 可保留材质面集并将其几何导出到所属零件。印花验收把烘焙遮罩过滤到目标级别，按物理坐标回查并与原始笔画 alpha 比对。

## Surface 3 和版本 5 容器

Surface 3 用 `intrinsic_atlas(model, size, gutter)` 建立全模型图集。`sampling_request(support, targetSize, featureMm, minTexels)` 接受原始面集或实测曲线。`sampled_atlas(model, size, gutter, request)` 按这份请求分配像素，可在末尾附加相对密度倍率。返回的 sampling 含实际达到的采样密度及 budgetMet。可用 `surface_region(patch)` 把任意选区写成面集。带空格的记录名可用引号声明，并用 saved 读回。

通用岛按连通分量的面法线点积划分有界角度区域，沿原网格邻接关系生长，在各岛自身的切平面内寻找包围矩形方向。碰到投影重叠时进一步分割。相同面编号的刚体副本使用相同的几何判据和消歧顺序。对环绕或别的几何曲线仍可使用 Surface 1、2 的算子。

对测量过的跨沿花纹，软件用横距、起止截面裁出局部渲染单元，把花纹宽度映到横轴，把截线的沿面弧长映到纵轴。三角形局部雅可比的最小奇异值给出最保守的采样密度，预算以目标贴图级别下每条细节的纹素数衡量。求解器先保留细节岛的像素再装箱基础面。预算超过图集容量时报告实际密度。烘焙后可对蒙版做方框滤波和双线性采样，复查两条边线。

版本 5 的 `surface-atlas/2` 记录以渲染三角形为行。faces 可重复，始终指向原始面。cornerUV 为 float64 × 3 × 2，island 为 uint32，refinedRows 只记录细分行号，对应的 cornerBarycentric 为 float64 × 3 × 3。普通行默认使用原始三角形三个角。加载时核对原面面积、重心权重及细分区域并集。原始点线面保留，导出的细节网格可包含额外共面的三角形。

`contact_course` 用两个零件接触处的独立原始边链验证整条带宽，容差为 0.0001 mm。中心及两侧截线均须经过同一对部件，边链须覆盖完整横向区间，证据记录在 contact 字段。计算保留两侧顶点身份以及各自的原始面。尖锐直角不能代替真实倒角。

`bake_base(atlasName, layers, [wood, brass], roughness, up, front, model)` 可独立生成三张 PBR 图。`decorate_base(atlasName, courseName, partName, baseName, artwork, inlay, repeatMm, model)` 在新的图集上重算基础配方后施加装饰。记录类型 `prop-paint/2` 的 application 为 base 或 decorated。旧版本的文件、环绕记录及已存图集继续可读。

`node_parent(region, parentName)` 在面集记录中声明层级。GLB 节点使用局部顶点和相对位移，每个三角形只有一个拥有者。无显式父节点的拉手只在与某块抽屉的表面距离足够小、并与第二候选有明确间隔时自动配对。未分类面保留在根节点。三角形 primitive 的 extras.surfaceSourceFaceAccessor 指向原始面号数组，工具可据此从游戏模型回查源几何。

## Surface 2 道具几何及容器版本 4

`surface 2` 支持原语言的点、边、面、记录与断言。程序可在一个事务中先记录选区，再用 `saved("名称")` 或变量名引用。在断言或烘焙失败时整次程序的记录都不会提交。旧版资产可直接读取。

版本 4 的记录使用 `properties` 描述类型、物理参数与小型索引，`arrays` 指定各二进制列的形状、路径与 SHA-256。每条记录都绑定基础几何标识。整桌图集直接记录原始面编号和每角 UV。

| 记录 | 列与含义 |
|---|---|
| `surface-index/1` | 每个原始三角面的连通分量号和局部面片号，均为小端 uint32。面片按共享流形边和相邻面法线夹角 2.5° 生长。 |
| `surface-region/1` | 升序、无重复的原始面号 uint32，可附 Agent 提出的部件名、依据和父区域。 |
| `edge-course/1` | 中心线及两条带边的逐段原始面、端点重心坐标、沿面弧长和上面／倒角／前面分段。长度输入为毫米。 |
| `surface-atlas/1` | faces 和 island 为 uint32，cornerUV 为 float64 × 3 × 2。记录分辨率、像素留白、占用率及优先岛的密度倍率。 |
| `prop-paint/1` | 保存艺术笔画图、底色、金属度／粗糙度、法线、图案遮罩及 SHA-256。导出时核查图集、曲线、图层和实际面选择。 |

`assembly_index`、`geometry_page` 读匿名几何。`part_region` 组合分量或面片，`facing_region` 以有向外法线及真实深度选表皮，`part_relation` 返回共边数、表面间距界和几何见证。部件名和材质来自 Agent 判断。

`edge_course(model, region, up, front, across, width_mm, top_mm, front_mm)` 在沿 cross(up,front) 的位置截取原生拓扑曲线，要求三个截面均先经过顶面、至少一个斜面，再到前面。端点横向漂移和倒角长度变化在当前容差内时才接受局部直纹带。真实开缝及未经建模的尖角无法通过。

`unwrap_atlas(model, size, gutter)` 将每个非退化三角形投向有符号的主轴平面。共边同向面组成岛。检测到岛内投影相交时重新切分，随后在不重叠的矩形中装箱，留白以像素计。`unwrap_detail(model, size, gutter, course, boost)` 单独提高承载图案的岛密度。烘焙支持到 4096²。小于一个纹素的岛采用该岛的面样本延拓。退化三角形会报告错误。

`pen_brush` 接受画布大小、线条、颜色、宽度与填充方式。`bake_object` 按物理位置计算木纹与图案沿面弧长，再写入整模 UV。木层可指定三维纤维轴，后写图层覆盖前层。可执行的完整几何及绘图程序见 [书桌示例](examples/Desk-030.surf)。

0.2 增加模型驱动的工具会话、连续站位的物理环绕和容器版本 3。关于新接口及材质记录，请参见 [Agent 模式](AGENT_MODE.md)。

0.2.1 仍读写上述三个容器版本。比例方案以普通记录保存。开放母版的路径回到原始三角面；其中的 seamPolicy、边界证据和实测绕行数保存在意图记录中，材质上的 openSeam 标志控制 GLB 与桌面端的纹理边界采样。

## 文件

.surfasset 是 ZIP 容器。manifest.json 使用 UTF-8。geometry/ 下各二进制列均按行优先、小端序、无填充保存。所有 ID 均从 0 开始，面内边引用另有符号编码。

| 列 | 元素类型 | 一行的含义 |
|---|---|---|
| positions | float64 × 3 | 顶点坐标，重复坐标可有独立身份 |
| edges | uint32 × 2 | 有向边的起点和终点顶点 ID |
| uses | int32 × 3 | 三角面的三条有向边。绝对值为边 ID 加一，正负号表示顺向和反向 |
| polygon_offsets | uint32 | 源多边形在 corners 的起止偏移，末尾多存一个总长度 |
| corners | uint32 | 每个源多边形按原绕序引用的顶点 |
| triangle_corners | uint32 × 3 | 每个三角面的三个源面角地址。一个三角形的三个角属于同一源多边形 |
| polygon_groups | uint32 | 每个源多边形的分组，索引到 meta.groups |
| texcoords、normals | float64 × 2、float64 × 3 | 第一套 UV 与法线的值表 |
| corner_uv、corner_normal | int32 | 每个源面角在上述值表里的索引，-1 表示缺失 |

三角面顶点是 corners[triangle_corners]。锚点保存原始三角面 ID 和三个非负重心权重，权重和为 1。三维位置由这三个顶点加权得到。沿公共边可以有两个面内地址。三维位置相等不足以确立两点的拓扑等价。

清单保存 format="surfasset"、version=1、meta、columns、geometry_id、programs 和 records。每个列描述包含 dtype、shape 和原始字节的 SHA-256。geometry_id 是 [meta,columns] 的规范 JSON 的 SHA-256。规范 JSON 使用 UTF-8、按键名排序、紧凑分隔和有限数值，字符串保留 Unicode。programs 以 UTF-8 源码的 SHA-256 去重。每条 record 包含程序标识、几何标识和 JSON 结果。载入时检查版本、长度、哈希、索引范围、每个三角面的一圈边端点以及记录归属。拓扑索引按需构建。

含大型母版记录的资产使用容器版本 2，几何列及语言版本仍为 1。记录中的 chart 描述 records/ 下的三个二进制列，均附路径、形状和 SHA-256。faces 为小端 uint32 的一维列，cornerUV 为 float64 × 3 × 2，cornerWeightsPattern 为 float64 × 3 × 3。解释器同时读取版本 1 内嵌 JSON 母版与版本 2 的二进制母版。几何和母版列按内容采样决定是否使用 ZIP DEFLATE 级别 1；校验值以解压后的原始字节计算。相同网格的几何标识独立于存储压缩方式。

OBJ 复用顶点索引所确定的边，同坐标拆点保留各自身份。不同源多边形内部的三角化对角线拥有独立边号。原生语言还能显式声明具有同一对端点的多条边。普通 OBJ 无法完整交付这种显式关系，导出器会给出诊断。OBJ 的点和折线顶点可保留，未被三角面使用的边作为线段保存。FBX 通过 ufbx 读取 ASCII 和二进制静态网格、每实例变换、单位与面角属性。FBX 骨骼、动画、形变目标、多套 UV、材质网络及源场景层级不属于 v1 交换范围。

## 程序

第一条有效行是 surface 1。每行一条语句，# 起始行内注释。整数、有限浮点数、字符串、布尔值、null 和列表可作值。标识符支持 Unicode。计量值使用资产单位；方向向量由几何操作归一化。

    program     = "surface 1", declarations*, statements*
    declaration = "unit" unit | "vertex" name "=" vector
                | "edge" name "=" name "->" name
                | "face" name "=" "[" signedEdge "," signedEdge "," signedEdge "]"
    signedEdge  = ("+" | "-"), name
    statement   = "let" name "=" expr | "record" name "=" expr
                | "emit" expr | "assert" expr
                | "if" expr, statements*, "end"
                | "for" name "in" expr, statements*, "end"

表达式支持函数调用、.字段、列表下标、括号、一元符号、四则运算、标量比较以及 not、and、or。布尔运算短路。let 在当前作用域绑定名称，循环和条件块建立子作用域。重复名称、负下标、错误类型、越界引用、断言失败会报告行号。build 接受几何声明，run 以给定资产作为 model。emit 输出 JSON；record 另行保存可回放的程序和完整结果。命令行用 --save 指定持久化目标。

selection 表示当前选区，CLI 默认选中 model。桌面会话复用根选区的邻接、流形、可定向性和边界索引，并缓存最近解析的程序。母版查询在大选区的第二次查点开始建立按三角形覆盖半径分组的空间索引。命中候选仍以二维重心坐标验证。

## 几何操作

| 操作 | 返回 |
|---|---|
| overview(p)、extent(p,axis) | 面数、边连通分量、包围盒、种子面；沿指定方向的投影范围 |
| components(p)、component(p,i)、component_at(p,face) | 按共享边划分的全部分量、第 i 个分量、包含某个面的一整块 |
| group(p,i)、select(p,faces)、band(p,axis,lo,hi) | 源分组、显式面集、面心投影在闭区间内的整三角面选区 |
| position(model,v)、face_info(p,f)、edge_info(p,e) | 原始顶点位置、源面及边号、某边的使用方向与相邻面 |
| anchor(p,f,weights)、across(p,f,side) | 原始表面地址与三维点；从面内第 0、1、2 条边跨越可达的面 |
| edge_distance(p,v,w) | 在网格边图上按边长求最短路，返回可达性和长度。连续曲面测地距离可以更短 |
| topology(p)、rims(p) | 计数、欧拉示性数、边界圈、非流形证据、可定向性、圆筒判定；分圈的边界顶点集合和中心 |
| section(p,axis,h) | 与平面 dot(X,normalize(axis))=h 的交集，包含闭环、开链、分叉、共面片及孤立切点 |
| curves(s)、curve(s,i)、anchors(c) | 全部截线、第 i 条截线、逐段的原始面及重心地址 |
| nesting(s) | 平面内闭合轮廓的包含、重合、接触或交叉关系。自交轮廓给出歧义标记 |
| scan(p,axis,levels) | 给定采样高度上的截线及相邻高度层之间的连接，适合粗读 |
| reeb(p,axis)、reeb_distance(p,v) | 分片线性高度场或边图距离场的 Reeb 图，含合并、分叉、平行弧、环数和源面证据 |
| spiral(p,v0,v1,turns)、auto_spiral(p,axis,outward,turns) | 指定两个边界锚点，或给定纵向及朝外方向后自动选点，计算正向或反向一圈 |
| route(w)、chart(w)、at_uv(w,u,v) | 成功环绕的贴面曲线、逐三角形参数化、从母版 UV 反查原网格锚点 |
| saved(name)、count(list) | 已持久化记录、列表元素数目 |

### 拓扑、分支与参数化的语义

拓扑报告以选中三角面及其边、顶点为域。面片按共享边可达。解释器检查边的使用次数、顶点的邻面扇是否唯一、边界度数和翻面奇偶约束。圆筒需要连通且可定向的二维流形、两圈边界和欧拉示性数 0。零面积三角形在几何路由前另行拦截。一个顶点上捏合的两张面会报告顶点异常，即使所有边都满足使用次数约束。

截面的交点以原始顶点或边 ID 拼接，相同三维位置的独立层继续分离。穿过现有网格边时只计该边一次；平面覆盖一个完整三角形时单列共面片。截面计算将距平面不超过投影值数值尺度约 8 个机器精度的点归到平面。截线终止位置会附带原始面、重心权重和命中的边界边。

Reeb 参考算法按实际浮点标量的全部不同顶点值处理，只用相对次序和相等关系。在每个顶点值处连接点、线及平台面，在相邻值的开区间连接穿过该区间的三角形，再压缩入度和出度均为一的常规节点。数学上的点相接也属于同一等值集。返回的图允许平行弧。高密度、很多不同高度的选区可能有大量区间穿越，完整构图的开销取决于这些穿越数；粗读可选 scan。

环绕在两个边界圈之间求网格边上的子午线，沿子午线切开，在矩形边界约束下求离散调和参数。解释器检查翻转与退化。参差边界可能把某三角形的三个顶点都压在矩形同一侧，解释器会在临时网格上做重心细分重新求解，并把所有结果映回原始面。正向以起始边界到终止边界的方向按右手规则定义；物理方向不确定时标为 chart_order。turns 接受 1 或 -1。失败用 invalid_surface、ambiguous_axis 或 no_chart 表示。

chart 的 faces 和 cornerUV 逐行对应。cornerWeightsPattern 按行号取模循环，给出参数三角形的三个角在源面内的重心权重。at_uv 直接返回原始面号、权重、三维位置。共享边允许多个等价面内地址。局部参数化可供母版绘制，标量 UV 的间距与真实毫米的间距一般不同。

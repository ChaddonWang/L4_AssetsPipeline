## USD\_Asset文件结构\(Path\)——单个资产文件存储结构

### 文件结构总览

交付根目录为 `{asset_name}/`，USD 内容放在其 `simready_usd/` 下。标准入口是 `{asset_name}/simready_usd/{asset_name}.usda`，不是交付根目录中的同名文件。

根目录 `{asset_name}/`下和`simready_usd/` 同级需要存在L3\.md/L4\.md/L5\.md 其中一个markdown文件。

根目录 `{asset_name}/`下和`simready_usd/` 同级可以存在`preview_ozoo/` 结构存放预览视频、json描述、检测报告等文件（质检完成前可以不存在）

`simready_usd/` 这一层目录下只能有入口这一个 USD 文件，其余 USD 都放进子目录；入口文件名必须包含资产根目录名 `{asset_name}`（NP\.005）。资产名、各级目录名和文件名只用 ASCII 字母、数字和 `.` `_` ，不能有中文和空格（NP\.002、NP\.003；校验器会检查入口所在全路径的每一级目录名）。入口文件的绝对路径不超过 260 个字符（NP\.004）。

```Plain Text
{asset_name}/
├── L3.md                             # L3.md / L4.md / L5.md 三选一，必交
├── preview_ozoo/                     # 可选：预览视频、JSON、检测报告
└── simready_usd/                     # ★ 这一层只能有入口一个 USD 文件（NP.005）
    ├── {asset_name}.usda             # ★ 文件名必须包含 {asset_name}（NP.005）
    ├── Payloads/
    │   ├── content.usda
    │   ├── geometry.usda
    │   ├── geometrylib.usd
    │   ├── materials.usda
    │   ├── collisions.usda
    │   ├── mdl/                      # ★ 仅用到 OmniPbr 变体时：MDL 文件随包存放（NP.008、AA.001）
    │   └── Physics/
    │       ├── physx.usda
    │       └── xiephysics.usda        # 本样例仅保留占位文件，不参与组合
    ├── Textures/
    │   ├── {material_name}_diffuse.png
    │   ├── {material_name}_normal.png
    │   └── {material_name}_orm.png
    ├── Previews/
    │   ├── thumbnails.png
    │   └── cover.jpg
    └── .thumbs/                      # ★ 必要项，必须随资产交付（SR.002）
        └── 256x256/
            └── {asset_name}.usda.png
```

除下文注明的 Kit 内置 MDL 模块例外外，资产包内所有 subLayers、payload、reference、贴图和 MDL 路径，都写成 `./` 或 `../` 开头的相对路径，不能指到 `{asset_name}/` 之外，并且每条路径都要能解析到真实存在的文件（AA\.001、NP\.007、NP\.008）。例如入口写 `@./Payloads/content.usda@`，`materials.usda` 里的贴图写 `@../Textures/xxx.png@`。不能引用资产包外的共享目录（如 `../../_shared/MDL/`），本项目对需随包交付的 MDL 使用包内相对路径；Kit 内置 MDL 模块的官方例外见下文。USD 层格式限 usd / usda / usdc / usdz，贴图格式限 png / jpg / jpeg / exr（AA\.002）。使用 MDL 时，其模块依赖按下述 MDL 条款处理。交付根目录的 L3\.md / L4\.md / L5\.md，以及 preview\_ozoo/ 中的 JSON、视频和检测报告属于交付附属文件，不受上述 USD 层与贴图扩展名列表限制。

### 文件结构内容边界

下列相对路径均以 simready\_usd/ 为起点。本节的目录、命名、包内相对路径与文件职责划分是项目交付通则；标注“SimReady 必要项”的 Profile 要求适用于 1\.1、1\.2 的刚体与关节道具（含采用 3DGS 双外观的此类道具）。柔体、线缆、粒子与流体按各自类型条款及目标运行时 Schema 验收，不要求补挂不适用的刚体 API。

#### **\{asset\_name\}\.usda——资产入口与元数据**

**SimReady 必要项：入口文件**

- `项目统一 upAxis = "Z"、metersPerUnit = 1、kilogramsPerUnit = 1；其中 Z-up 与米制对应 UN.006、UN.007。`必须有 `defaultPrim`，文件里只有这一个根 Prim，类型是 Xform（HI\.001、HI\.003、HI\.004）。

- 根 Prim 不写任何 xformOp：平移为 0、无旋转、缩放为 1（VG\.025）。摆放由引用它的场景决定。

- SR\.004 必要项：下面 11 个字段必须在入口根层 customLayerData 与入口旁同名 \{asset\_name\}\.json 的并集中完整存在，且均不为空。USD 侧允许顶层字段或嵌套 SimReady\_Metadata；每个字段只能出现在 USD 或 JSON 一侧，不能重复，写在 Prim 的 customData 里不算。本项目统一将这 11 个字段写入入口层 customLayerData\.SimReady\_Metadata，不再在同名 JSON 中重复；统一存储位置是项目约定。

    - `author`（string）：作者或单位

    - `asset_name`（string）：资产名

    - `asset_type`（string）：资产类型，如 `prop`

    - `asset_license`（string）：许可，如 `proprietary`

    - `category`（string）：分类，如 `furniture`

    - `source_file`（string）：生成本资产的源文件名

    - `usd_date_generated`（string）：生成日期，格式 YYYY\-MM\-DD

    - `qcode`（string）：Wikidata Q 码，如 `Q42177`

    - `rigid_body_count`（int）：刚体数量

    - `asset_extents`（float3）：包围盒三边尺寸，单位米

    - `mass`（float）：总质量，单位千克

- 入口旁必须有缩略图 `.thumbs/256x256/{asset_name}.usda.png`（SR\.002）。

1. 资产的基本默认参数

    defaultPrim

    kilogramsPerUnit

    metersPerUnit

    upAxis

2. 定义component xform

    assetInfo

    apiSchemas: GeomModelAPI

3. Payload引用content\.usda

4. 记录 `assetInfo.identifier`、`assetInfo.name`、`assetInfo.version` 和 `extentsHint`。

5. 资产分类已实现：根 Prim 应用 `SemanticsLabelsAPI:class`、`SemanticsLabelsAPI:wikidata_qcode`同时为必选项，写入对应 `semantics:labels:*`；样例为 `slotter` 和 `Q19768`。

6. 保留 `customLayerData` 内的 `SimReady_Metadata`、`assetKey`、`displayName`、生成日期、生成器、目标 Isaac Sim 版本，以及 validation 的 profile、版本和状态。根 `customData` 保留 articulated / container / graspable / class 等实际属性。

7. 独立资产包不内嵌全局 PhysicsScene。样例声明 embeddedPhysicsScene = false；场景级重力、步长与全局求解器配置仍归 Stage。1\.6 为包含粒子系统、地面等内容的场景示例，其 PhysicsScene 属于场景级，不是独立资产包入口的例外。

#### **Payloads/****content\.usda****——组合与变体**

**SimReady 必要项：content\.usda**

- `subLayers` 列表里的路径都以 `./` 开头（AA\.001）。

- Material 变体：不论选中哪个选项，每个渲染材质的 `outputs:surface` 都必须连着 UsdPreviewSurface（VM\.PS\.002）。OmniPbr 只能在同一个 Material 上追加 `outputs:mdl:surface`，不能把 UsdPreviewSurface 换掉。

- 项目约定：OmniPbr 变体所需、允许分发的 MDL 模块及其依赖随资产包交付（如 Payloads/mdl/），使用相对于声明层的 \./ 或 \.\./ 路径。Foundation 2026\.08\.0\-post1 对 Kit 内置 MDL 模块（如 OmniPBR）有免随包交付的例外，不能一概认定 @OmniPBR\.mdl@ 必然解析失败；采用该例外时必须注明目标 Kit / Isaac Sim 版本及模块依赖，并在目标运行时验证解析成功。

- 各子层里用 `over` 写的 Prim，必须在某一层有 `def` 定义，合成后不留只有 `over` 的 Prim（HI\.010）。

1. component的asset

2. 定义sublayer顺序引用

    content\.subLayers 仅组合基础 geometry\.usda、geometrylib\.usd；materials、collisions、Physics 层通过对应变体中的 references 组合，避免重复加载。

3. component 三种Scope结构定义

    Geometry

    Materials

    Physics

4. 定义所有的变体选项

    1. 材质变体集名为 Material，默认选项为 UsdPreview；OmniPbr 等扩展选项仅在其材质网络与依赖已实现并验证后加入。

    2. 碰撞变体=Collision；

    3. 物理变体集名为 Physics，默认选项为 PhysX；XiePhysics、Newton、MuJoCo 仅在对应层与运行时支持已实现并验证后加入。本文件树示例中的 xiephysics\.usda 只是占位文件，因此示例不声明可选择的 XiePhysics 选项，也不引用该占位层；实际资产在完整实现并验证 XiePhysics 层后，可以提供对应选项。

    physx，一个子组件上面可以出现不同类型的碰撞体

    XiePhysics：建议同一子组件在当前生效的 Collision 变体内使用相同 typeName 的碰撞体，此项不强制；PhysX 无此限制。

5. 三种 references 都显式指向 `/<asset_name>`。入口到 content 使用 payload，content 内上述功能层使用 references，不能混写为“所有文件均为 sublayer”。

#### **Payloads/****geometry\.usda****——结构与可读几何属性**

**SimReady 必要项：geometry\.usda**

- 每个 Visual Mesh 都要有合法的 `extent`（VG\.002）。

- Labels 下的几何 Prim 写 `purpose = "guide"`（VM\.MAT\.001）。

- 任意两个可见的 Mesh 不能点、拓扑、位置都完全相同（VG\.008）。

1. 刚体子组件（1\.1、1\.2 及线缆中的刚体连接件）使用平铺的 subcomponent Xform，并始终保留 Visuals、Collisions、Labels 三个 Scope；Labels 无源标签时为空，有标签时才生成其子 Prim。柔体 surface / volume 的仿真 Mesh / TetMesh 直接位于柔体主体下，不为套用刚体目录而移入 Collisions；线缆的 BasisCurves 按 1\.5 保持在其主体下。各类型的层级以第 1 节对应结构树为准。

2. 子级 Mesh 等 Boundable 几何上写有效的 float3\[\] extent；subcomponent Xform 的整体包围盒由子级几何计算，不以在 Xform 上自定义同名 extent 属性替代。需要缓存模型整体包围盒时，在适用的模型 Prim 上按 GeomModelAPI 使用 extentsHint。

3. 记录visual mesh模型中人类易理解的相关参数且不能缺少

    每个可视 Mesh 独立声明 `primvars:displayColor`、`purpose = "render"`、`visibility = "inherited"`、`extent`、`doubleSided` 及所需的局部 xform。样例的 displayColor 使用 constant 插值。



4. 记录标签，Labels 下如果放了 Mesh、Cube、Sphere、BasisCurves 这类几何 Prim（例如抓取点标记），必须写 `uniform token purpose = "guide"`，否则会被当成可渲染几何，要求绑定渲染材质（VM\.MAT\.001）。语义标签不靠 Labels Scope 表达，写在资产根 Prim 的 `SemanticsLabelsAPI` 上（SL\.001）。

5. 所有的subcomponent都并列排在Geometry Scope下，不再套用父子级

6. 可视 Mesh 的拓扑、点、法线及 GeomSubset 的索引数据归 geometrylib；碰撞 Mesh 的对应数据归 collisions；柔体 Mesh / TetMesh、线缆曲线的仿真几何数据按各类型 Schema 放在其仿真几何 Prim 上，由 geometrylib 保存基础几何、Physics 层保存仿真 API 与参数。质量、关节及 PhysX 参数归 physx，不在 geometry 层重复定义。

#### **Payloads/****geometrylib\.usd****——可视网格数据**

**SimReady 必要项：geometrylib**

- 每个 Mesh 必须有法线。`normals` 和 `primvars:normals` 二选一，不能两个都写（VG\.027）；法线数值要合法（VG\.028）。

- `subdivisionScheme` 写 `"none"`，几何用非细分 Mesh 表示（VG\.MESH\.001）。

- 网格拓扑合法（VG\.014），面的绕序与 `orientation` 表示的朝向一致（VG\.029）。

1. `geometrylib.usd` 保存**可视 Mesh 的几何数据**：

    int\[\] faceVertexCounts

    int\[\] faceVertexIndices

    normal3f\[\] normals 或 normal3f\[\] primvars:normals（二选一，插值和索引与几何匹配）

    uniform token orientation

    point3f\[\] points

    uniform token subdivisionScheme

    primvars:st

    GeomSubset

2. 同一可视 Mesh 及其 GeomSubset 在 `geometry.usda`、\`geometrylib\.usd\`、\`materials\.usda\` 中参与组合或绑定时，必须使用一致的 Prim 路径。

3. 碰撞 Mesh 自身的拓扑保存在 collisions，不因“拓扑属于 geometrylib”而从碰撞层拆走。

#### **Payloads/****materials\.usda****——渲染材质与绑定**

**SimReady 必要项：materials\.usda**

- 每个 Visual Mesh 必须直接绑定渲染材质；用了 GeomSubset 时每个 subset 都要绑。不用 collection 方式绑定（VM\.MAT\.001）。绑定的目标必须是本资产 `Materials` Scope 下的材质（VM\.BIND\.001）。

- 每个渲染材质的 `outputs:surface` 连到 UsdPreviewSurface，输入的类型和取值按 UsdPreviewSurface 规范写（VM\.PS\.001、VM\.PS\.002）。

- 每个渲染材质应用 `SemanticsLabelsAPI:material`，并在 `semantics:labels:material` 里写材质类别，如 `"metal"`、`"plastic"`、`"wood"`（SL\.MAT\.001）。物理材质不需要。

- 每个贴图节点（UsdUVTexture）显式写 `inputs:sourceColorSpace`（VM\.TEX\.003）。实测 normal、ORM 不写或写 `"auto"` 都不通过。

    - `tx_basecolor`：`"sRGB"`

    - `tx_emissive`：`"sRGB"`

    - `tx_normal`、`tx_ORM`、`tx_mask`：`"raw"`

1. 定义材质和mesh的引用关系

2. 定义材质shader

    使用usd preview shader

3. 贴图种类

    tx\_basecolor,tx\_emissive,tx\_normal,tx\_mask,tx\_ORM



#### **Payloads/****collisions\.usda**

**SimReady 必要项：collisions\.usda（以下 PhysicsMeshCollisionAPI、physics:approximation 与 Collision 方案要求针对刚体碰撞体；柔体仿真网格及线缆曲线使用各自仿真 Schema，不额外强加刚体 MeshCollisionAPI。独立代理的 purpose 规则见下文。）**

- 刚体专用碰撞体及与可见外观分离的仿真 / 碰撞代理写 uniform token purpose = "guide"（VM\.MAT\.001）。`purpose` 留默认时，碰撞体会被当成可渲染几何，要求绑定渲染材质。`visibility` 仍按下文保持 `inherited`。

- 碰撞 Mesh 必须有有效的 normals 或 primvars:normals（二选一）以及 extent，解析形状也要有 extent（VG\.027、VG\.002）。

- 碰撞 Mesh 不能和外观 Mesh 的点、拓扑、位置完全相同（VG\.008），也就是不能把外观网格原样复制一份当碰撞体。确实需要同一份几何时，该碰撞体单独设 `visibility = "invisible"`，并保持 `purpose = "guide"`（RB\.010）。

- `PhysicsMeshCollisionAPI` 只用在 Mesh 上，并且同时带 `PhysicsCollisionAPI`（RB\.COL\.001、RB\.COL\.002、RB\.COL\.003）。

- Sphere、Capsule、Cylinder、Cone 及适用的 Points 碰撞体检查合成世界变换的等比缩放；不能只看自身 scale。Mesh/Cube 按其运行时允许的规则处理。（RB\.COL\.004）。

1. **文件职责**

- 定义各子组件 `Collisions` 下的碰撞体及其几何数据。

- 定义资产根 Physics Scope 下的刚体物理材质，包括摩擦、恢复系数等，并通过 material:binding:physics 绑定到刚体碰撞体。柔体与线缆的专用物理材质、主体 API 和材料绑定由对应 Physics 层维护，不混用 PhysicsMaterialAPI 与 OmniPhysics 材料参数命名空间。

- 碰撞 Mesh 的点、拓扑、法线和包围盒保存在本层，不拆入可视网格的 `geometrylib.usd`。

2. **碰撞体字段与 API**

- 所有碰撞体应用 `PhysicsCollisionAPI`。

- Mesh 碰撞体同时应用 `PhysicsMeshCollisionAPI`；解析形状不应用该 API。

- Mesh碰撞体记录有效的 `extent`；非细分 Mesh 提供有效的 `normals` 或 `primvars:normals`，两者不同时声明。

- 本节的 guide 规则适用于刚体专用碰撞体与独立仿真 / 碰撞代理，默认 visibility = "inherited"；需要显式隐藏时可设为 "invisible"。柔体或线缆若同一几何同时承担可见外观与仿真 / 碰撞，不因带 PhysicsCollisionAPI 就设为 guide，应保留其可见 purpose 并绑定渲染材质；第 1 节中与 Visuals 分离的仿真网格则设为 guide。

- 通过 `material:binding:physics` 绑定物理材质，与可视网格的渲染材质区分。

- PhysX 专用的 `contactOffset`、\`restOffset\` 等参数归 `Physics/physx.usda`。

3. **碰撞方案与命名**

- 在 `content.usda` 中定义名为 `Collision` 的变体集，选项名称由用户自定义，通常按碰撞类型或生成方法命名。若存在 `convexDefault` 选项，将其设为默认选择；否则，使用明确指定的其他选项作为默认选择。

- 当 `Collision` 变体集选择 `convexDefault` 时，\`Collisions\` Scope 下的每个碰撞几何体必须为 `Mesh` prim，并应用 PhysicsCollisionAPI 和 PhysicsMeshCollisionAPI。在每个碰撞 Mesh prim 上设置 `uniform token physics:approximation = "convexHull"`，使物理引擎使用该 Mesh 的凸包作为碰撞形状。

- 当 Collision 变体集选择其他选项时，\`Collisions\` Scope 下允许使用 Mesh 或目标运行时支持的 USD 原生解析形状，如 Cube、Sphere、Capsule、Cylinder、Cone；各类型仍须满足相应碰撞 API、extent 和世界缩放要求。针对 XiePhysics，建议同一子组件在当前生效的 Collision 变体内使用相同 typeName 的碰撞体，此项不强制；PhysX 无此限制。

- 碰撞体名称应稳定、唯一且可追踪；collision名字统一设置为subcomponent\_collider\_01/02/03

4. **质量与验证要求**

- 避免无必要地复制外观网格作为碰撞体；确需复用时，记录用途并按指定验证器版本检查。

- Sphere、Capsule、Cylinder、Cone 等解析碰撞体应检查包含父级变换后的世界缩放，挂载设置形状相关的参数不能为负，满足目标运行时要求。

- **经目标 Isaac Sim 版本验证，最终凸包有效、满足所需 GPU 兼容性，且代表性接触测试无异常时，可记录例外并通过验收。**

#### **Payloads/****Physics/physx\.usda**

**SimReady 必要项：physx\.usda**

- 资产至少有一个带 `PhysicsRigidBodyAPI` 的 Prim（RB\.001），刚体只能挂在 Xform 这类可变换的 Prim 上（RB\.003）。

- 每个刚体保留 `PhysicsMassAPI`，并写 `physics:mass`，单位千克（RB\.007）。校验器目前只检查 API 是否应用，要求原文是必须有质量值。

- 刚体 Prim 不能放在 instance 里（RB\.005），变换里不能带斜切（RB\.009）。

1. physx物理相关物理参数

2. actuator定义

3. Attachment constraint定义

4. Joint constraint定义

#### Textures/

贴图格式限 png、jpg、jpeg、exr（AA\.002），默认使用png。单边不超过 16384 像素（VM\.TEX\.001）。贴图只放在本资产的 `Textures/` 下，不引用资产包外的贴图（AA\.001）。

1. 存放各种PNG贴图

#### Previews/

SimReady Foundation 认的缩略图是入口旁的 `.thumbs/256x256/{asset_name}.usda.png`（文件名是入口文件全名再加 `.png`），属于必要项（SR\.002）。它和 `Previews/` 并存，可以由 `thumbnails.png` 缩到 256×256 得到。

1. 此目录中的预览缩略图文件名为 `thumbnails.png`。

Previews需要至少一张真实渲染图，主图默认：1024×1024、正交投影、45° 水平角、25° 俯视角、主体最长边占比约60\- 80%，使用相同的 IsaacSim Default Stage 背景和灯光，可增加他视角图，细节图。

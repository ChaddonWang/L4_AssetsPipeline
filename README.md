# L4 Assets Pipeline · 布料工作台

ozoopipe 用于制作单件服装和片状布料的三维资产。桌面工作台提供参考图生成原模、网格归一化、布料网格加工和柔体 USD 交付。命令行处理已有的三维源资产，每次运行一件。

## 启动

从仓库根目录执行。首次启动会在仓库中建立 Python 虚拟环境并安装依赖。Linux 需要 Python 3.11 或更高版本。Windows 请安装 64 位 Python 3.11。

```bash
./run.sh
./run.sh cloth --help
```

Windows 对应 `run.bat` 和 `run.bat cloth --help`。桌面默认加载一个可以离线运行的布料网格示例。用「产线模板」打开生产模板，填好输入并切到「API 实时」后运行。

## 输入从哪里来

### 图片或款式描述

> **流程稳定性**　从图片或款式描述生成服装原模的流程目前不稳定。正式生产建议优先从 [已有三维布料原料](#已有三维布料原料) 开始。

在桌面选择 `garmentRawNative`。输入同一件衣服的一张或多张参考图，也可以填写一段款式描述。只有文字时，先生成参考图。正、背、侧面可作为同件服装的多视图证据。支持 PNG、JPG、JPEG、WEBP、BMP、TIFF、TIF 和 GIF，GIF 取首帧。

原模写到该次运行的本地节点目录。保留参考和姿态网格、原生 UV、纸样与网格对照报告。取最后通过检查的 GLB 作为下面的三维输入，即可继续制作 SimReady 资产。原模的准备条件及结果位置见 [参考图与文字生成服装原模](docs/garment-raw.md)。 只有款式文字时，可直接使用 [短袖 T 恤提示词案例](docs/garment-raw.md#提示词案例)。

### 已有三维布料原料

`cloth` 接受本地路径或 `omniverse://` Nucleus URI。范围为单件服装或毛巾等片状布料，原料应包含可识别的布层、版片、接缝和开口。单位、上轴和依赖贴图需要能从源文件或导入参数确定。

- **已有 `3d_raw` 的资产目录**。将 `--source` 指向 `3d_raw/` 的上一级。直接子文件支持 OBJ、FBX、USD、USDA 和 USDC。优先选 `<资产名>_raw.usdc`。只有同名的 FBX 和 OBJ 时选 FBX。目录中有多个独立候选时，用 `--relative-file` 指定文件名；贴图放在所选模型旁的 `textures/`。
- **普通三维原模**。传明确的模型文件，或传仅含一个顶层主模型的资产目录。支持 OBJ、FBX、GLB、glTF、USD、USDA、USDC、USDZ，以及由 Assimp 读入的 PLY、STL、OFF、DAE、3DS 和 BLEND。保留 MTL、缓冲区、USD 依赖和贴图等实际引用的文件。归一化上限为 512 个文件、总计 1 GiB、目录深度 10 层。先在任务目录整理出 `3d_raw/<资产名>_raw.usdc`，再进入布料加工。
- **已分组的柔体网格**。已有 Sim 和 High 时用 `--template surface`。提供分组 FBX 或米制 Z-up 的单层 USD、USDA、USDC。Sim 使用三角面，两组网格的法线须与面绕序一致。保留用于贴图的 UV，缺省材质由转换阶段补齐。可选的 Bind 姿态须成对提供并与对应网格保持拓扑点序。目录输入需能筛出唯一候选，或有可识别的 `<资产名>_methodDefault`。有歧义时直接指定文件。

桌面模板从「Switch · 原料来源」选择本地路径或 Nucleus 路径。普通网格可先用 `NormalizeResource` 生成标准原料，已有分组网格则用 `deformableUsdAssetStd`。照片和款式文字通过桌面的原模模板输入，命令行的 `--source` 指向三维资产。

## 本机依赖和 API

- 布料生产默认使用 Houdini 22 的 `hython` 完成均匀三角重网格、Low 四边面布线、UV 展开与打包以及 High 细分。可用 `HOUDINI_HYTHON` 指定可执行文件。缺少可执行的 `hython` 时，桌面执行日志或命令行标准错误会先显示依赖错误，随后自动使用本地备用算法。Houdini 启动、许可或加工失败时会保留失败信息。
- 本地备用使用 PyMeshLab 进行三角重网格。Low 保留开口附近的布层面流，在版片内部做全局三角面配对。UV 仍按指定缝展开并打包，High 仍使用 Catmull–Clark 与双线性面角 UV。两条路径都执行开口、网格与 UV 验收。四边面目标数为近似值，复杂部位可保留三角面。
- 布料原料 FBX 由随应用安装的 Assimp 导入，保留层级变换和面角 UV，网格以三角面表示。分组 FBX 交接和导出使用 Autodesk FBX SDK 和 C++ 编译器。通过 `FBX_SDK_ROOT` 指定 SDK 安装位置。
- 完整 USD 交付使用 Isaac Sim 6.2 生成预览。通过 `ISAACSIM_PYTHON` 指定其 `python.sh` 或 `python.bat`。
- Nucleus 使用与 Python 匹配的 NVIDIA OmniClient。必要时设置 `OMNI_CLIENT_PATH`。命令行使用 OmniClient 默认登录会话，桌面也可以为当前会话登录。

发布版首次启动时从空的用户 API 配置开始。可在「产线 → API 连接设置」填写 Key、自定义地址和模型模板，或在运行环境中设置对应的 `OPENAI_API_KEY`、`DEEPSEEK_API_KEY`、`ANTHROPIC_API_KEY`、`TRIPO_API_KEY`。桌面和命令行共用本版的设置和系统密钥环。官方端点和节点所需的模型预设内置在程序中。默认布料产线使用 OpenAI 和 DeepSeek。参考图到原模还会使用 Tripo，具体以模板节点的 API 页签为准。

## 预检和交付

```bash
./run.sh cloth --source /path/to/garment_asset --output /path/to/deliveries --check
./run.sh cloth --source /path/to/garment_asset --output /path/to/deliveries

./run.sh cloth --template surface --source /path/to/garment.usdc --output /path/to/deliveries
```

`--check` 读取来源并检查模型选择、模板、API 配置及适用的本机依赖。Surface 预检还执行源网格原生回读。`status: ready` 表示可以继续执行。生产各阶段的几何、USD、预览和发布验收随正式运行完成。

`--output` 填本地目录或 Nucleus 发布目录。程序按资产名组织交付目录。如果目标已经是同名资产根，则直接使用该根。标准入口位于 `<资产根>/simready_usd/<资产名>.usda`。

```text
<资产根>/
├── L4.md
└── simready_usd/
    ├── <资产名>.usda
    ├── Payloads/               # 几何、材质和 PhysX
    ├── Textures/               # 有贴图时生成
    ├── Previews/thumbnails.png
    └── .thumbs/256x256/
```

随入口保留整个资产目录，包括引用的层、贴图、物理材料和预览。向同一资产根重复发布会更新交付清单中的文件。需要同时保留两个交付时，使用不同的输出根。任务快照、日志、几何中间产物和验收证据留在本地 `outputs/cloth-runs/` 的独立任务目录，可用 `--work-dir` 更改。

成功时命令返回 JSON，`status` 为 `verified`，`entry` 是实际发布并回读的入口，`run_directory` 是运行记录目录。验收覆盖静态 USD 的结构、依赖、几何角色、绑定、材质、物理属性和发布文件哈希。动态仿真结果需在目标仿真环境中另行验证。桌面还可在「交付格式」选择分组 FBX，或查看中间网格 USDC。

## 常见输入与交付问题

- **找到多个源模型**。有 `3d_raw/` 时用 `--relative-file`，普通目录和已分组网格则直接传模型文件路径。
- **USD 依赖缺失**。还原入口文件与 Payload、贴图的相对目录。Surface 模板的单层输入须带齐所引用的贴图，贴图放在模型旁的 `textures/`。
- **预检或运行失败**。根据终端报错检查对应的 API 和本机依赖。正式运行创建任务目录后，可从终端打印的路径查看节点日志和验收报告。

## 本地验证

```bash
./run.sh --smoke
python -m pip install -e '.[dev]'
python -m pytest -q
```

无图形桌面的 Linux 可用 `QT_QPA_PLATFORM=offscreen ./run.sh --smoke`。离线示例会导入布料网格、检查网格并生成预览节点结果。

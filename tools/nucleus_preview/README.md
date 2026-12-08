# Nucleus 实时网格对照

在网页中浏览 Nucleus 或本机文件夹，按源文件名称自动分组并对照 `sim`、`visual_low`、`visual_high`。不修改远端或本机源模型，不需要 Isaac Sim 正在运行。

## 启动

从项目根目录启动。

**Linux**

```bash
./tools/nucleus_preview/start.sh --open
```

**Windows PowerShell**

```powershell
.\tools\nucleus_preview\start.bat --open
```

浏览器入口是 `http://127.0.0.1:8778/`。服务只绑定本机，终端按 Ctrl+C 停止。重复启动会复用现有工具。可用 `--port 8779` 另选端口，或用 `--root "C:\Assets\Clothes"`（Windows）等本机路径或 Nucleus URI 指定默认目录。

启动脚本会查找已安装 Isaac Sim 中的 OmniClient，沿用 Omniverse Hub 登录会话。遇到访问错误，请在 Hub 确认服务器和账号。其他安装位置可设置 `OMNI_CLIENT_PATH`；使用其他 Python 可设置 `PREVIEW_PYTHON`，其版本必须匹配 OmniClient 的 Python 二进制。当前机器已用项目 `.venv` 的 Python 3.11 与 Isaac Sim 6.0.1 自带 OmniClient 实际验证。

## 使用

1. 点击「浏览目录」，进入目标目录，再选择当前文件夹；或粘贴 `omniverse://` 地址 / 本机绝对路径。
2. 自动扫描当前目录及下级目录，左侧列出资产，单击资产即可同时显示三种网格。
3. 支持同步旋转、缩放、平移，正面 / 背面 / 侧面 / 斜视、单组放大、开口边、非流形边、UV 放大和 PNG 导出。
4. 默认每次检查完成后 5 秒再检查源文件；隐藏页面暂停检查，回到页面恢复。仅当文件的版本、修改时间、大小或分组变化时重载模型。更新保留视角；断网保留已有画面并显示错误，恢复后重试。

识别文件名中的独立 `sim`、`low`、`high` 标记，兼容 `cloth_sim.fbx`、`cloth_visual_low.fbx`、`cloth_render_high.fbx`、`visual low.obj`。按所在文件夹与去除类型标记后的文件名前缀分组。`simple`、`highlight` 不会误识别。缺少的类型明确留空。同组有 FBX 和 OBJ 时优先 FBX，卡片下方可切换。

扫描深度可选 1 / 3 / 5 层，默认 3 层，最多 300 个目录。跳过 `website`、`3d_raw`、`raw`、`textures`、`backup`、`preview` 等目录，选择这些目录本身时仍会扫描。单文件限制 256 MB。

## 预览范围

- 支持二进制 / ASCII FBX 与多边形 OBJ，直接读取真实源文件，不依赖 `catalog.json` 或打包的 `model_view.json`。
- 采用统一灰模检查几何及 UV，不显示贴图材质；SIM 是仿真网格预览，不运行物理仿真。
- FBX 使用文件单位、UpAxis 和节点层级变换，统一转换为米 / Y-up。OBJ 没有标准单位与朝向元数据，按当前资产库的厘米 / Y-up 约定解释。
- 保留原始多边形边线和每角 UV；显示表面时才三角化，不给四边面边线增加对角线。统计按源顶点索引计算，不合并 UV 接缝或不同 Mesh 的顶点。
- 暂不直接读取 USD / Alembic / GLTF。角色目录中需要有 FBX / OBJ 且文件名带类型标记。

## 开发与验证

运行不依赖 Node 或 CDN，`web/viewer.js` 已构建。修改前端源码后安装并构建：

```bash
cd tools/nucleus_preview
npm install
npm run build
```

也可复用已安装依赖：`PREVIEW_NODE_MODULES=/绝对路径/node_modules node tools/nucleus_preview/build.mjs`。`build.mjs` 在构建时为 Three.js FBXLoader 加入原始多边形与 UV 提取，以及 GlobalSettings 读取；检测到上游代码不匹配会使构建失败。Three.js 采用 MIT 许可证，随附于 `THIRD_PARTY_LICENSES.txt`。

检查：

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tools/nucleus_preview/tests/test_server.py
PREVIEW_NODE_MODULES=/绝对路径/node_modules node tools/nucleus_preview/build.mjs --test
node /tmp/nucleus-preview-geometry-test.mjs
```

几何检查使用合成 OBJ 核对负索引、单位、面角 UV 和原始四边面。持有旧版对照数据时，可以通过 `PREVIEW_FBX_FIXTURES` 指向含 `offline_comparison/manifest.json` 的本地目录，追加 FBX 实测清单对比。服务测试覆盖分组、重复格式选择、增删改文件、签名更新、目录地址和 ETag。

SDK 接口依据为本机 OmniClient 的 `_omniclient.pyi` 与实现：只调用 `initialize`、`list`、`stat`、`read_file` 及客户端配置接口。渲染基于 [Three.js FBXLoader](https://threejs.org/docs/#examples/en/loaders/FBXLoader)。

---
name: usd-asset-package
description: 按项目 USD 资产规范拆分入口、Payloads、物理、材质、预览及 L3/L4/L5 文件，并检查组合依赖和交付目录。
---

# USD Asset 文件拆分与检查

从最终交付目录打开入口并加载 payload，逐一选择已声明的变体，检查依赖、关系目标和缩略图。按资产类型选择验收条款，分别记录结构回读、渲染和仿真结果。下列原文章节给出层的职责、检查编号和适用范围。

来源为《USD资产结构规范_20261123版》。

1. 检查交付根的 `L3.md`、`L4.md`、`L5.md` 三选一，打开 `simready_usd/<asset_name>.usda`。核对根 Xform、defaultPrim、米制、千克、Z-up 和来源元数据。
2. 沿入口 payload 进入 `Payloads/content.usda`。只有 geometry 与 geometrylib 作为基础 sublayer。Material、Collision、Physics 各通过自己的变体 reference 指向资产根。
3. 核对文件职责。可读几何属性归 geometry，视觉和柔体仿真基础拓扑归 geometrylib，着色与绑定归 materials，基础物理材质归 collisions，PhysX 参数及约束归 Physics/physx。
4. 检查每个变体的包内依赖、关系目标、几何属性与贴图色彩空间。对照真实主预览和入口同名的 256 像素缩略图。迁移资产后从新目录重新加载入口。
5. 刚体和关节道具按 Foundation 2026.08.0-post1 的 Robotics-Prop 4.0.0 必要项校验。柔体按 surface 或 volume 专章与运行时 schema 校验。

逐项验收时参阅[原文的文件结构与验收条款](references/asset-files.md)。


## Nucleus 服装库发布

在 `Clothes/<asset_name>/` 下，`3d_raw/` 是原料子目录，`<asset_name>/` 是中间交付子目录，`simready_usd/` 是最终资产子目录。中间 USDC 位于 `<asset_name>/<asset_name>.usdc`。最终 Write 的目标是外层资产根，规范入口是 `Clothes/<asset_name>/simready_usd/<asset_name>.usda`。入口相对路径已在包内清单中，发布解析时只拼接一次。核对中间与最终目标，以及清单中应位于资产根的等级文档。

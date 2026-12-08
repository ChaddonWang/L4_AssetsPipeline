---
name: deformablecloth
description: 为 AI 资产归一化声明服装原料 USDC 的输出格式、文件结构和贴图目录。
disable-model-invocation: true
---

# deformablecloth — 外部模型的原始文件格式归一化

只把外部模型转换为产线可读取的原始 USDC，整理实际使用的贴图，等待后续处理。

```text
<asset_id>/
└── 3d_raw/
    ├── <asset_id>_raw.usdc
    └── textures/               # 仅有实际使用的有效贴图时创建
```

- 输出必须是真实二进制 USDC，不能改扩展名冒充转换。
- 目录输入已有明确的 `3d_raw/*_raw.*` 时，以原始入口为候选，不把后续方法文件或 sim/high 处理结果替代原始模型；多个主模型无法判定时直接报错。
- 仅转换文件表示，保留模型形体、部件、变换、面、UV 和已有材质绑定。不补洞、不重拓扑、不修复、不生成 sim/low/high、方法版本或 SimReady 成果。
- OBJ 和原生 USD 保留原多边形；其它格式的导入器允许以等价三角面表达原面，并在报告中记录。这不提供原生控制点／面 ID 不变的承诺，不代替绑定点序校验。
- 不创建后续阶段的目录、空文件或待办占位。没有贴图不创建空 textures。
- 只迁移实际使用的有效依赖；贴图统一放在 `3d_raw/textures/`，引用改成包内相对路径。未被引用、无关或失效文件不迁移。
- 原资产只读，结果写入独立的新资产目录。审计记录留在节点运行目录，不混进 3d_raw。
- AI 无法判断、主模型不明确、模型无效、必要依赖缺失、贴图损坏、转换失真或结果不合规时直接报错停止；不降级、不修复、不发布半成品。
- 资产 ID 由本次输入决定，只用 ASCII 字母、数字和下划线。单位或朝向未知时不猜测、不重缩放。

```normalization
{
  "version": 1,
  "preset": "deformablecloth",
  "output_path": "3d_raw/{asset_id}_raw.usdc",
  "texture_directory": "3d_raw/textures"
}
```

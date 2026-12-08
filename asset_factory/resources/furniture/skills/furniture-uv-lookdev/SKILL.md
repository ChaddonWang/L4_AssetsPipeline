---
name: furniture-uv-lookdev
description: 根据家具最终四边面和 UV 验收图提取可观察材质，规划补绘和 USD Preview Surface 通道。
---

检查目标零件的朝向、装配归属、UV 岛比例与主纹方向。参考图里选择光照平缓且单一材质占满的样片，框芯边界、落影和高光附近改用另一块可见区域。只把坐标写给原始参考图。每块样片记录能使用的零件与朝向；照片中看不到的背板、内侧与切口沿用同类工艺补绘。区分木材纵纹和端面，编藤按单元尺寸延续，石材按台板尺度定纹理频率。
用漫反射色描述材料底色。粗糙度记录表面抛光程度，金属度依据裸金属、涂层或非金属判断。给微结构提供粗细和方向，便于在实际 UV 上核对。BaseColor 使用 sRGB；粗糙度、金属度与切线空间法线作为线性数据处理。

参考 [Blender UV 工作流](https://github.com/EL4CTEO/blender-skills/blob/1a1cc6c49312f9f370aae86f52b7b907f29c94f6/skills/blender-retopology-uv/SKILL.md)、[Blender PBR 材质工作流](https://github.com/EL4CTEO/blender-skills/blob/1a1cc6c49312f9f370aae86f52b7b907f29c94f6/skills/blender-pbr-materials/SKILL.md) 和 [OpenUSD Preview Surface 规范](https://openusd.org/release/spec_usdpreviewsurface.html)。

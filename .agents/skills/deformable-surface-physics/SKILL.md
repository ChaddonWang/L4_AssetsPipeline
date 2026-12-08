---
name: deformable-surface-physics
description: 在米制 Z-up 的 deformable surface 资产中设置或核查 PhysX 主体、Sim 碰撞和材料参数。
---

# Surface 推荐物理参数

先读取源中已经标定的值及单位。按下列清单补缺，记录总质量的测量或估算依据。检查合成后的属性 owner、类型、材质绑定和实际后端。

来源为《USD资产结构规范_20261123版》。

默认 PhysX 参数

```Python
柔体主体 /<asset_name>/Geometry/<Name> 上推荐挂载（与 OmniPhysicsDeformableBodyAPI、PhysxSurfaceDeformableBodyAPI 所在 Prim 一致；下列主体参数不写在子级 Sim001 Mesh 上）
bool omniphysics:deformableBodyEnabled = 1
float omniphysics:mass = 根据实际情况
uint physxDeformableBody:collisionIterationMultiplier = 4
uint physxDeformableBody:collisionPairUpdateFrequency = 4
bool physxDeformableBody:enableSpeculativeCCD = 1
float physxDeformableBody:linearDamping = 1
float physxDeformableBody:maxDepenetrationVelocity = 1
float physxDeformableBody:maxLinearVelocity = 2
bool physxDeformableBody:selfCollision = 1
float physxDeformableBody:selfCollisionFilterDistance = 0.002  # 仅在 restOffset 不超过 0.001 m 时满足下限
uint physxDeformableBody:solverPositionIterationCount = 60
Sim001 Mesh 上应用 PhysxCollisionAPI
float physxCollision:contactOffset = 0.007  # 厚度为 0.006 m 时的推荐起点
float physxCollision:restOffset = 按目标叠层间距显式设定
PhysicsMaterial 上推荐挂载
# 写入 physxDeformableMaterial:* 字段时，应用 PhysxSurfaceDeformableMaterialAPI（组合所需基础 API）。
# 当前 Omni PhysX 实现不支持下列三个注释字段；保留参考值，不作为生效默认参数写入。
float omniphysics:density = 200
float omniphysics:dynamicFriction = 0.45
float omniphysics:poissonsRatio = 0.3
# float omniphysics:staticFriction = 0.6  # Schema 参考值，当前 PhysX 不生效
float omniphysics:surfaceBendStiffness = 500
# float omniphysics:surfaceShearStiffness = 20000  # Schema 参考值，当前 PhysX 不生效
# float omniphysics:surfaceStretchStiffness = 200000  # Schema 参考值，当前 PhysX 不生效
float omniphysics:surfaceThickness = 0.006
float omniphysics:youngsModulus = 800000
float physxDeformableMaterial:bendDamping = 0.8
float physxDeformableMaterial:elasticityDamping = 0.5
```

## Isaac Sim 6.2 的接触间距排查

- 从最终 Stage 读取启用的后端、碰撞及物理变体、`metersPerUnit`、合成缩放、地面碰撞体和 Sim 网格的属性来源。分别测量静止时 Sim 到地面、两层 Sim 之间的间距。阴影和 Visual 表面位置可用于定位，距离以碰撞几何实测为准。
- `contactOffset` 控制接触开始检测的余量。无标定值时仍以材料厚度的约 1.17 倍为起点。用 Sim 网格上显式的 `restOffset` 控制贴地和叠层的静止间距。相同布层的目标静止间距约为两倍 `restOffset`，可从目标间距的一半起测，再按实测微调。省略 `restOffset` 会走运行时默认，不能依赖较小的 `contactOffset` 自动压低静止间距。
- 在 Sim 网格的 PhysX 层核对 `contactOffset > restOffset >= 0`。在主体 Xform 核对 `selfCollisionFilterDistance >= 2 * restOffset`，无标定值时从下限起测。此属性会过滤过近的自碰撞对，调大它会改变过滤范围。保留自碰撞开启，用实际折叠检查穿插。
- 若静止接触间距已合适，折弯仍偏硬，再固定碰撞设置单独对照 `omniphysics:surfaceBendStiffness`。PhysX 的边弯曲刚度随该值和材料厚度的三次方变化。确认材料厚度有标定依据，调厚度时同时复查质量和弯曲响应。

**towel001 对照**。原包材料厚度 6 mm、`contactOffset` 7 mm、`restOffset` 未设、主体过滤距离 2 mm。用同一资产在原生 GPU PhysX、60 Hz 下做平放落地和同一柔体主体内的两片 Sim 局部网格叠层测试。静止离地约 20 mm，叠层中位间距约 40.5 mm。单独把 `contactOffset` 从 7 mm 提到 15 mm，两个间距基本相同。单独将 `restOffset` 设为 1 mm，两项间距降到约 1 mm 和 2.5 mm。目标叠层间距约 6 mm 时可从 `restOffset = 0.003` m、`selfCollisionFilterDistance = 0.006` m、`contactOffset = 0.007` m 起测。该组实测离地约 3 mm，叠层约 6.5 mm。

对完整 Sim 网格使用同一初始 U 形做了三秒释放对照。最高 Sim 点由原设置下的约 96 mm 降到上述 3 mm rest offset 方案下的约 21 mm。固定碰撞设置后，将 `surfaceBendStiffness` 从 500 调到 50，最高点进一步降到约 13 mm。50 是本例的刚度对照值，实际参数按目标布料弯曲表现标定。

[NVIDIA PhysX 接触与静止偏移](https://nvidia-omniverse.github.io/PhysX/physx/5.5.1/_api_build/classPxShape.html) · [Omni PhysX 柔体主体 Schema](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/dev_guide/deformables/physx_deformable_schema.html) · [Omni PhysX Surface 材料限制](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/dev_guide/deformables/deformable_bodies.html#material-limitations)

## XiePhysics

这版规范限定布料膜模型为 `quadratic`，没有给出一组可直接发布的 XiePhysics 默认数值。转换到该后端时，依据实际安装的 schema 核对命名空间、owner、类型、单位和语义映射，再用目标运行时验证。只实现了 PhysX 的资产只声明 PhysX 选项。

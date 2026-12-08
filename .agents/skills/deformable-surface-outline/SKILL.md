---
name: deformable-surface-outline
description: 按项目规范组织和检查柔体 surface 的 USD 大纲、网格角色、绑定姿态与材质关系。
---

# 柔体 Surface 大纲

将交付的 High 作为 Visual，将最终 Sim 直接放在柔体主体下。用同角色的 bind 网格填写绑定姿态，先核对点数和面索引顺序。没有独立姿态时用本角色原始点。Low 是制作过程网格。软连接的目标路径随 Sim 迁移，顶点编号保持不变。

来源为《USD资产结构规范_20261123版》。

### 柔体surface资产

DeformableSurface 不按 Robotics\-Prop 4\.0\.0 刚体 Profile 验收，按本节柔体条款与目标运行时的柔体 Schema 验收；不要求为满足刚体必要项而补挂 PhysicsRigidBodyAPI 或 PhysicsMassAPI。

#### USDSchema结构要求

`OmniPhysicsBodyAPI` 是柔体主体 API 的组合基础；不要求重复手工列入 authored `apiSchemas`。Surface 的 PhysX 专用 API 同样可组合其基础 API。

```XML
/<asset_name>                              [Xform | kind=component | defaultPrim]
│
├── Geometry                             [Scope | kind=—]
│   └── <Name>                          [Xform | kind=subcomponent]
│       │  apiSchemas:
│       │    OmniPhysicsDeformableBodyAPI
│       │    PhysxSurfaceDeformableBodyAPI（按需：PhysX 专用参数）
│       │    MaterialBindingAPI
│       │  rel material:binding:physics → /<asset_name>/Physics/PhysicsMaterial
│       │
│       ├── Visuals                     [Scope | kind=—]
│       │   └── <Name>                  [Mesh | kind=—]
│       │       rel material:binding → /<asset_name>/Materials/M_<Name>_001
│       │       apiSchemas:
│       │         MaterialBindingAPI
│       │         OmniPhysicsDeformablePoseAPI:bind
│       │
│       ├── Labels                      [Scope | kind=—]（源有标签时）
│       │   └── <label>                 [保持源 prim type | kind=—]（几何 Prim：purpose = "guide"）
│       │
│       └── <Name>_Sim001               [Mesh | kind=—]
│           uniform token purpose = "guide"
│           apiSchemas:
│             OmniPhysicsSurfaceDeformableSimAPI
│             PhysicsCollisionAPI
│             OmniPhysicsDeformablePoseAPI:bind   （用于显式记录绑定姿态）
│             MaterialBindingAPI
│
├── Materials                            [Scope | kind=—]
│   └── M_<Name>_001 …                  [Material | kind=—]
│       │  apiSchemas: SemanticsLabelsAPI:material
│       └── <source_shader_network>     [Shader … | kind=—]
└── Physics                             [Scope | kind=—]
    └── PhysicsMaterial                 [Material | kind=—]
        apiSchemas:
          OmniPhysicsDeformableMaterialAPI
          OmniPhysicsSurfaceDeformableMaterialAPI
          PhysxSurfaceDeformableMaterialAPI（按需：PhysX 专用材料参数）
```

#### 其他规范要求

##### **添加Visual渲染材质语义schema**
渲染 Material有 `SemanticsLabelsAPI:material`，并按要求写入：

`semantics:labels:material = ["fabric"]`

`semantics:labels:material = ["metal"]`等内容

##### **simmesh需要有网格法线**

##### **网格朝向声明 orientation = "rightHanded"；同时提供与面的绕序、插值和数量匹配的 normals 或 primvars:normals。orientation 本身不替代法线数据。**

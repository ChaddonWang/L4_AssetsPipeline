"""Surface template for already grouped FBX or USD geometry handoffs."""
from .ai_cap import settings
from .graph import Graph
from .recognition import cloth_skill_root


SURFACE_ASSET_TEMPLATE = "deformableUsdAssetStd"


def surface_asset_template():
    graph = Graph(SURFACE_ASSET_TEMPLATE)
    skills = cloth_skill_root()
    package = [str(skills / "usd-asset-package" / path) for path in ("SKILL.md", "references/asset-files.md")]
    outline = [str(skills / "deformable-surface-outline/SKILL.md"), *package]
    physics_skill = [str(skills / "deformable-surface-physics/SKILL.md")]

    def add(kind, title, x, y=160, **params):
        node = graph.add(kind, x, y, **params)
        node.name = title
        return node

    local = add("file_path", "本地 FBX / USD 地址", 0, 400)
    remote = add("omniPath", "Nucleus 资产地址", 0, 90)
    switch = add("path_switch", "Switch · 输入地址", 345, source=0)
    check = add("deformable_surface_check", "输入检查 · 柔体 FBX / USD", 705)
    physics_plan = add("ai_recognize", "AI · Surface 物理配置", 1110, api_profile="deepseek_fast",
                       skill_files=physics_skill,
                       outputs={"physics_parameters": "object", "reason": "text"},
                       instruction="依据输入检查报告与 Surface 参数规范配置 PhysX。physics_parameters 是平坦 JSON，"
                                   "键为规范支持的 USD 属性全名，值的类型须与规范一致。"
                                   "只有源报告有标定依据时才指定覆盖项。执行器沿用已有标定，并用规范推荐值补齐缺项。"
                                   "仅有实测质量依据时填写 omniphysics:mass，否则按 Sim 面积、密度和厚度估算。"
                                   "reason 记录采用的依据。")
    physx = add("surface_physx", "添加 PhysX · 交付 USD", 1500)
    physx.parameter_ports = ["physics_parameters"]
    physics_fix = "调整物理配置"
    physics_check = add("ai_validate", "AI 检查 · Surface 物理回读", 1890, api_profile="deepseek_fast",
                        skill_files=physics_skill, recovery_points={physics_fix: physics_plan.id},
                        instruction="验收添加物理后的单层 USD。核对原生回读的 PhysX Schema、属性类型与所属 Prim、"
                                    "主体与 Sim 的物理材质绑定、参数回读、Sim 面积及质量依据。"
                                    "核对 Sim 网格的 contact offset 略大于物理材质厚度。"
                                    "中间文件以根 Xform 为柔体主体，分层转换后物理属性迁移到 Geometry 下的主体。"
                                    "以原生回读的测量和明确通过项为依据，本阶段验收静态 USD 物理配置。")
    plan = add("ai_recognize", "AI · 柔体 USD 任务规划", 2300, api_profile="deepseek_fast",
               outputs={"mode": "text", "body_name": "text", "material_labels": "object", "reason": "text"},
               instruction="根据输入检查报告中的资产名、角色、Bind、单位、材质及贴图，确认柔体 surface 的转换方案。"
                           "mode 固定为 deformable_surface。body_name 留空沿用资产名，只有明确的源主体名才填。"
                           "material_labels 只填写报告中有依据的材质标签，保留已确认的源语义。"
                           "reason 简述 High、三角 Sim、可选 Bind 与材质的映射。保留原有点序与多边形。"
                           "Low 和独立 Pose 组是源检查证据。分层转换应保留已写入并回读的 PhysX 参数。",
               skill_files=outline)
    convert = add("usd_asset_convert", "转换 · Deformable Surface", 2680)
    convert.parameter_ports = ["mode", "body_name", "material_labels"]
    write = add("write", "Write · 完整 USD Asset", 3070, mode="path")
    write.ai_cap = settings(write.kind, {
        "api_profile": "deepseek_fast", "skill_files": package, "fields": [],
        "instruction": "结合转换报告和 resolved_write 核对发布根及规范入口。"
                       "默认入口在源外层资产目录下的 simready_usd，等级文档在同一资产根。"
                       "记录实际目标和清单依据，parameters 留空。",
    })
    readback = add("usd_delivery_readback", "回读 · 已写出 USD", 3505)
    fix = "复查转换规划"
    validate = add("ai_validate", "AI 检查 · USD 结构与交付", 3885, api_profile="deepseek_fast",
                   instruction="复核实际发布入口。依据原生报告检查文件哈希、组合依赖、米制 Z-up、"
                               "Sim 和 Visual、法线插值及绕序、Bind Schema 与点数、材质绑定路径、"
                               "预览尺寸、等级文档和变体选项。原生回读的测量和明确通过项即为验收证据。"
                               "验收范围为静态 USD 交付，预览仅核对入包及尺寸，无需像素、相机或仿真证据。",
                   skill_files=outline, recovery_points={fix: plan.id},
                   report_checks=[{"field": "report." + field, "value": value, "repair": fix} for field, value in (
                       ("passed", True), ("package_bytes_match", True), ("composition_errors", []),
                       ("unresolved_dependencies", []), ("physics_material_bound", True),
                       ("usd_preview_surface_bound", True), ("units.up_axis", "Z"),
                   )])
    begin, end = graph.nodes["begin"], graph.nodes["end"]
    begin.x, begin.y = 345, -50
    end.x, end.y = 4265, 160
    chain = [begin, check, physics_plan, physx, physics_check, plan, convert, write, readback, validate, end]
    for left, right in zip(chain, chain[1:]):
        graph.connect(left.id, "exec", right.id, "exec")
    for source, port in ((local, "file_path"), (remote, "omni_path")):
        graph.connect(source.id, port, switch.id, port)
    graph.connect(switch.id, "asset_source", check.id, "asset_source")
    graph.connect(check.id, "report", physics_plan.id, "report")
    graph.connect(physics_plan.id, "physics_parameters", physx.id, "param_physics_parameters")
    graph.connect(physics_plan.id, "reason", physics_check.id, "text")
    graph.connect(physx.id, "report", physics_check.id, "report")
    graph.connect(check.id, "report", plan.id, "report")
    for field in convert.parameter_ports:
        graph.connect(plan.id, field, convert.id, "param_" + field)
    for left, right in ((check, physx), (physx, convert), (convert, write), (write, readback)):
        graph.connect(left.id, "asset_files", right.id, "asset_files")
    graph.connect(convert.id, "report", write.id, "ai_context")
    graph.connect(readback.id, "report", validate.id, "report")
    graph.set_group("地址与输入检查", "#648092", [node.id for node in (local, remote, switch, check)])
    graph.set_group("Surface 物理添加与回读", "#685474", [node.id for node in (physics_plan, physx, physics_check)])
    graph.set_group("USD 转换与写出", "#729e88", [node.id for node in (plan, convert, write)])
    graph.set_group("最终 USD 格式验收", "#779ac9", [node.id for node in (readback, validate)])
    return graph

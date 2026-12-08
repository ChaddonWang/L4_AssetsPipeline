"""Shared parameter definitions for the node inspector and MCP consumers."""
from dataclasses import dataclass
import json
import math

DEFAULT_OMNI_PATH = ""
GEOMETRY_TOOLS = ("remesh", "reduce", "tetmesh", "coacd", "polyhole")
CLOTH_EXPORT_FORMATS = {"cloth_fbx": "fbx", "cloth_usd": "usd"}
CLOTH_EXPORT_OPTIONAL = frozenset({"bind_sim", "bind_high", "attachment"})
LEGACY_MESH_PARAMETERS = {
    "remesh": ("mode", {"houdini_uniform": "two_pass_uniform"}),
    "quad_remesh": ("algorithm", {"houdini": "quad_dominant"}),
    "uv_layout": ("method", {"abf": "conformal", "scp": "harmonic"}),
    "cloth_panel_uv": ("method", {"abf": "conformal", "scp": "harmonic"}),
}


def migrate_mesh_parameters(kind, params):
    if kind in LEGACY_MESH_PARAMETERS:
        key, aliases = LEGACY_MESH_PARAMETERS[kind]
        value = params.get(key)
        if isinstance(value, str) and value in aliases:
            return {**params, key: aliases[value]}
    return params


@dataclass(frozen=True)
class Field:
    name: str
    label: str
    default: object
    low: float = 0
    high: float = 0
    choices: tuple = ()

    def read(self, value):
        expected = type(self.default)
        if expected in (list, dict) and isinstance(value, str):
            value = json.loads(value)
        if expected is float and type(value) is int:
            value = float(value)
        if type(value) is not expected:
            raise ValueError(f"{self.label} 的参数类型不正确")
        if expected in (int, float) and not (math.isfinite(value) and self.low <= value <= self.high):
            raise ValueError(f"{self.label} 需要在 {self.low}–{self.high} 范围内")
        if self.choices and value not in self.choices:
            raise ValueError(f"{self.label} 允许值为 {', '.join(self.choices)}")
        return value

    def schema(self):
        kinds = {bool: "boolean", int: "integer", float: "number", str: "string", list: "array", dict: "object"}
        result = {"type": kinds[type(self.default)], "default": self.default, "description": self.label}
        if type(self.default) in (int, float):
            result.update(minimum=self.low, maximum=self.high)
        if self.choices:
            result["enum"] = list(self.choices)
        return result


@dataclass(frozen=True)
class Tool:
    title: str
    subtitle: str
    description: str
    inputs: tuple
    outputs: tuple
    fields: tuple = ()

    @property
    def defaults(self):
        return {field.name: field.default for field in self.fields}

    def parameters(self, params):
        values = {}
        for field in self.fields:
            try:
                values[field.name] = field.read(params.get(field.name, field.default))
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"{self.title} · {field.label}（{field.name}）: {exc}") from exc
        return values


HINGE_PART_CODES = ("B01", "B02", "B03", "B04", "H01", "H02", "L01", "L02", "L03", "L04", "P01", "F01")

TOOLS = {
    "hinge_atlas_views": Tool("装配图册 · 正交三视图拼版", "ATLAS VIEWS", "将正、顶、侧原图同尺度排成一张 PNG，供 Tripo 单图建模。", ("images",), ("images",)),
    "hinge_parts_assemble": Tool("Blender · 工具箱分件装配", "HINGED VISUAL ASSEMBLY", "从图册对位和复用 Tripo 原件，测量拓扑、卡扣和开盖扫掠。", (*HINGE_PART_CODES, "file_path"), ("model","images","report")),
    "garment_design_input": Tool("读取服装设计","GARMENT INPUT","接收原图或文字。",("text","image"),("text","boolean")),
    "garment_native_reference": Tool("读取 Tripo 建模参考","TRIPO REFERENCES","读取规划指定的真实视图或云端补视图请求。",("file_path",),("images","object")),
    "garment_coordinate_reference": Tool("参考图坐标尺","IMAGE GRID","在规划专用图上标注归一化坐标，原图单独用于建模。",("images",),("images",),(Field("panel_candidates","标注候选部件",True), Field("include_clean","同时送入无标尺原图",False))),
    "garment_native_register": Tool("Tripo 版片原姿对位","NATIVE PART REGISTRATION","根据参考图对位版片并分配空材质。",("object","work_items","asset_files"),("model","asset_files","report")),
    "garment_sleeve_trim": Tool("修整袖内游离窄条","SLEEVE TRIM","沿独立细条连接到袖筒的根部修整。",("model","asset_files","report"),("model","asset_files","report"),(Field("job","目标袖片 ID",""),)),
    "garment_armhole_sew": Tool("袖窿版片缝合","SEW ARMHOLES","识别面层与里层的闭合边界，按弧长缝合并回读。",("model","asset_files","report"),("model","asset_files","report")),
    "garment_sewn_pose": Tool("缝合后展开 A-pose","SEWN A-POSE","按规划展开已缝袖筒并复核环缝拓扑。",("model","asset_files","report"),("model","asset_files","report")),
    "garment_native_folds": Tool("版片褶线与细节","TRIPO FOLD DETAIL","按唯一规划师标注的片内褶线修整 Tripo 成衣并回读。",("model","asset_files","report"),("model","asset_files","report")),
    "garment_native_jobs": Tool("准备 Tripo 建模任务","TRIPO JOBS","按唯一规划准备整衣原图或独立裁片图，不输入已有模型。",("object","images","pattern_plan","asset_files"),("object","asset_source"), (Field("whole_from_pattern","按总体规划生成整衣",False),)),
    "garment_native_publish": Tool("交付 Tripo 版片","NATIVE TRIPO MESH","保留云端生成的顶点、面和 UV，记录部件材质及任务来源。",("object","work_items"),("model","asset_files","report")),
    "garment_reference": Tool("服装参考输入", "GARMENT REFERENCES", "读取参考图、款式案例与打版参数，仅有文字时先生成服装参考图。",
                              ("text", "image"), ("text", "boolean", "document", "report")),
    "garment_evidence": Tool("整理服装多视角参考", "GARMENT VIEW REFERENCES", "拆分生成视角和细节，裁取原图细节并匹配实测案例。",
                             ("image", "images", "object", "boolean", "document"), ("images", "document", "asset_files")),
    "garment_proportions": Tool("预览轮廓与学习比例", "LEARNED GARMENT PROPORTIONS", "量取原图轮廓，结合其他配对样本推定宽厚比供版师采用。", ("image",), ("report",)),
    "garment_panel_catalog": Tool("版片可见性索引", "PANEL VIEWS", "渲染已有裁片的编号及四向可见范围，供 AI 对照原图选片。", ("model","images","asset_files"), ("images","report")),
    "garment_panel_jobs": Tool("准备 Tripo 版片任务", "PANEL JOBS", "按 AI 计划从指定参考图提取每片输入，保留裁片 ID、方向和来源。", ("object","model","images","report"), ("asset_source","object"), (Field("from_pattern_plan","按纸样匹配可见版片",False),)),
    "garment_panel_image": Tool("读取本次建模参考", "PANEL IMAGE", "从当前循环项读取一张已隔离的部件图或整衣图。", ("file_path",), ("images",)),
    "garment_panel_result": Tool("确认当前版片网格", "TRIPO PANEL RESULT", "接收 Tripo 几何与任务 ID，核对 GLB，将该版片结果写入 ForEach Work Items。",
                                 ("model",), ("model", "report")),
    "garment_pattern_apose": Tool("验收后 · A-pose 与袖口展开", "A-POSE FROM SEWN GARMENT", "在已验收成衣的同一拓扑上展开袖筒，保留缝线、UV 和材质。",
                                   ("model","asset_files","report"), ("model","asset_files","report")),
    "garment_panel_assemble": Tool("Tripo 版片回缝与材质分组", "PANEL ASSEMBLY", "将生成曲面配准到对应裁片，沿原缝线拼合并写出每片独立材质槽。", ("object","model","asset_files","images","report","work_items"), ("model","asset_files","images","report"), (Field("preserve_pattern","保留底模拓扑与 UV，写入空材质",False),)),
    "garment_clearance": Tool("校验后 · 裤腿与吊坠间隙","GARMENT CLEARANCE","对接近的自由裤腿、吊坠做渐变位移。保留原模并记录实测间隙。",
                              ("model","asset_files","report"),("model","asset_files","report"),
                              (Field("gap_percent","自由端目标间隙（衣高 %）",5.0,0.0,9.0),
                               Field("parts","识别部件","自动",choices=("自动","裤腿与吊坠","仅吊坠")),
                               Field("pendant_group","附加吊坠组名",""))),
    "garment_tripo_export": Tool("整衣 OBJ 与原始贴图模型", "TRIPO GARMENT OUTPUT", "保留原始 GLB，另存应用场景变换后的 OBJ 供几何对照。",
                                ("model",), ("model","asset_files","report"), (Field("front_axis","Tripo 原模正面","+X",choices=("+X","-X","+Z","-Z")),
                                 Field("pose_sleeves","尝试长袖 A-pose", False), Field("reference_obj","验收原模 OBJ（可选）",""))),
    "garment_refit": Tool("本地修版复缝", "GARMENT PATTERN REVISION", "根据原图轮廓修改衣长，比较重新缝合后的实测误差与自交数。",
                          ("model","asset_files","images","image","report","text","object"), ("model","asset_files","images","report"),
                          (Field("max_change","单轮版长变化上限",0.18,0.0,0.35),Field("spacing_cm","修版网格间距（厘米）",1.0,0.6,2.0))),
    "garment_flounce": Tool("斜荷叶片与接缝", "FRONT FLOUNCE PANEL", "按原图定位独立的前裙荷叶片，保存上缘接缝锚点、裁片坐标和自由下缘。",
                            ("model","asset_files","images","report","object"), ("model","asset_files","images","report"), (Field("base_only","仅生成荷叶片结构",False),)),
    "garment_benchmark": Tool("原模几何对照", "GARMENT REFERENCE BENCHMARK", "可选填同款本地 OBJ，仅用于生成后的几何验收。", ("model","report","images"), ("report","images"),
                              (Field("reference_obj","验收原模 OBJ（可选）",""),)),
    "garment_pattern": Tool("参数化服装打版", "SEWING PATTERN", "按规划生成厘米制裁片、裁片图和配对缝线。",
                            ("object", "asset_files"), ("asset_files", "images", "report"),
                            (Field("sewing_reference", "保存底版参数的可实现范围与调整记录", False),)),
    "garment_wrinkles": Tool("多视角褶皱", "GARMENT WRINKLES", "按各视图的褶线调整缝合成衣的表面几何。",
                             ("asset_files", "model", "object", "image"), ("model", "asset_files", "images", "report"),
                             (Field("strength", "褶皱强度", 1.0, 0.0, 2.0),)),
    "garment_drape": Tool("服装缝合与垂坠", "PATTERN DRAPE", "沿版型缝线拼接，输出带版片 UV 的底模。校准参考图袖向时保护独立袖口形状。",
                          ("asset_files", "image", "object"), ("model", "asset_files", "images", "report"), (
                              Field("spacing_cm", "打版网格间距（厘米）", 1.0, 0.6, 2.0),
                              Field("fit_reference", "输出照片参考姿态", False),
                          )),
    "furniture_intake": Tool("家具参考建档", "FURNITURE REFERENCES", "保存原始描述、参考图、像素尺寸与文件摘要。",
                             ("text", "image"), ("text", "images", "asset_files"), (
        Field("measure_elevation", "识别正交箱体立面", False),
    )),
    "tripo_visual_export": Tool("原生网格分件与 Y-up 导出", "P2 VISUAL MESH",
        "保留原始多边形与贴图，按连通区域拆成独立对象，输出 Y-up USDZ。", ("model",), ("model", "report"),
        (Field("split_parts", "自动拆分连通件", True),)),
    "furniture_raw_study": Tool("双姿态与 Tripo 原模整备", "HINGED RAW STUDY",
        "留存闭合、展开图例与原始资料，检查 Tripo 原生分件，重建并检查水密外表，提供定向视图供结构分析。",
        ("asset_files","closed_image","open_image","model"), ("asset_files","images","report")),
    "furniture_blockout": Tool("分件参数白模", "FURNITURE BLOCKOUT", "执行 CAD 布尔配方并输出四视图、各部件拓扑和净空实测。",
                               ("object", "text", "asset_files", "mechanism_plan"), ("model", "images", "report", "text", "asset_files")),
    "furniture_retopo": Tool("精模与四边面重拓扑", "QUAD RETOPOLOGY", "细化倒角并按零件重建封闭四边面，复测装配净空。", ("asset_files", "report"), ("asset_files", "model", "report")),
    "furniture_unwrap": Tool("四边面 UV 展开与验收", "UV ATLAS", "为每件生成独立图集、接缝和面角 UV，检查越界、重叠和退化。", ("asset_files",), ("asset_files", "images", "text", "report"), (
        Field("resolution", "每件贴图边长（像素）", 1024, 256, 4096),
    )),
    "furniture_swatch": Tool("材质样片分镜", "SWATCH LAYOUT", "把材质 ID、行列顺序、表面工艺和纹理尺度写入补绘指令。", ("text", "object"), ("text",)),
    "furniture_bake": Tool("参考取样与 UV 烘焙", "TEXTURE BAKE", "按材质来源和面朝向，将参考样片与补绘样片烘到验收后的 UV。", ("asset_files", "object", "image"), ("asset_files", "report")),
    "furniture_publish": Tool("四边面 USD 材质交付", "USD PREVIEW SURFACE", "绑定默认材质分区或逐件贴图，回读四边面、面角 UV、材质和装配。", ("asset_files",), ("asset_files", "model", "images", "report"), (
        Field("surface_mode", "表面材质", "baked", choices=("baked", "placeholder")),
    )),
    "furniture_finish": Tool("家具美术精修与交付", "FURNITURE ART DELIVERY", "在已评审的 CAD 上细化，写出视觉 USD、材质和部件索引并回读。",
                             ("asset_files", "report", "object"), ("model", "images", "report", "asset_files")),
    "omniPath": Tool("omniPath", "NUCLEUS PATH", "列出 Nucleus 目录的直接子项，或读取单个文件的元数据。", (), ("omni_path",), (
        Field("uri", "Nucleus 目录或文件地址", DEFAULT_OMNI_PATH),
    )),
    "mesh_import": Tool("导入网格", "MESH IMPORT", "读取本地 OBJ / FBX / USD、归一化资产、omniPath 或 Switch 所选来源，保留多边形作为后续处理输入。", ("omni_path", "asset_files", "file_path", "asset_source"), ("model",), (
        Field("file", "本地文件（未连接 omniPath 时使用）", ""),
        Field("relative_file", "相对 Nucleus 路径（omniPath 指向目录时必填）", ""),
        Field("raw_asset", "从资产的 3d_raw 读取并统一到厘米 / Y-up", False),
        Field("flat_towel_midsurface", "从平铺封闭毛巾薄壳实测中面", False),
        Field("legacy_scale_to_cm", "OBJ / FBX 导入坐标到厘米的比例", 1., .0000001, 1e6),
        Field("legacy_up_axis", "OBJ / FBX 导入坐标的上轴", "Y", choices=("Y", "Z")),
    )),
    "mesh_inspect": Tool("网格检查", "MESH INSPECTION", "输出连通域、边界点序、非流形、面形统计及可选自交检测。", ("model",), ("model", "report"), (
        Field("self_intersections", "检测自交", True),
        Field("seam_candidates", "为 AI 测量候选版片缝线", False),
        Field("seam_tolerance", "候选缝线距离上限（模型单位）", .08, .000001, 100),
        Field("require_valid_surface", "退化、非流形、自交或绕序冲突时停止", False),
        Field("report_failures", "将失败写入报告，交给下游校验节点", False),
        Field("min_equilateral_fraction", "三角面三个内角均在 55–65° 的最低占比（0 关闭）", 0., 0., 1.),
        Field("max_edge_direction_bias", "平铺网格 XZ 边方向集中度上限（0 关闭）", 0., 0., 1.),
        Field("expected_components", "预期连通块数量（-1 仅记录）", -1, -1, 1000000),
        Field("expected_boundary_loops", "预期自由边界环（-1 仅记录）", -1, -1, 1000000),
    )),
    "mesh_extract": Tool("提取指定面", "EXTRACT POLYGONS", "按显式面 ID 提取版片或局部参照，保留面角 UV 并输出源点面映射。", ("model",), ("model", "report"), (
        Field("faces", "保留的源面 ID 列表", []),
        Field("component_seeds", "保留连通块的种子面 ID 列表", []),
        Field("keep_all_if_empty", "未指定面时保留所有原始面", False),
    )),
    "mesh_match_seams": Tool("匹配版片缝线", "MATCH PANEL SEAMS", "在指定源版片对的自由边上匹配连续点对，保留未指定的真实开口。",
                             ("model", "selection"), ("pairs", "report"), (
        Field("component_pairs", "允许连接的源种子面对", []),
        Field("allow_empty", "允许已连通的表面无额外缝线", False),
        Field("tolerance", "最大匹配距离（模型单位）", .08, .000001, 100),
        Field("minimum_pairs", "每条缝线所需最少匹配点", 4, 2, 1000),
    )),
    "mesh_plan_seams": Tool("试缝规划校验", "SEAM PLAN PREFLIGHT", "在临时网格上分别验证 Sim 和 Visual 的选片、接缝、连通块及开口预测。",
                             ("model",), ("report",), (
        Field("sim_components", "Sim 源版片", []),
        Field("sim_seams", "Sim 源版片对", []),
        Field("sim_openings", "Sim 开口", 0, 0, 1000000),
        Field("visual_components", "Visual 源版片", []),
        Field("visual_seams", "Visual 源版片对", []),
        Field("visual_openings", "Visual 开口", 0, 0, 1000000),
        Field("visual_parts", "Visual 连通块", 1, 1, 1000000),
        Field("tolerance", "试缝距离上限（模型单位）", .08, .000001, 100),
    )),
    "mesh_contact_repair": Tool("局部自交修复", "LOCAL CONTACT REPAIR", "对自交邻域做限位移修整，保留点面顺序并记录剩余自交。",
                                ("model",), ("model", "report"), (
        Field("max_displacement", "最大位移（模型单位）", .45, .000001, 100),
        Field("iterations", "局部修整迭代次数", 10, 1, 30),
    )),
    "mesh_collar_flow": Tool("领区面流校验", "COLLAR FACE FLOW", "按归一化领区检查边长比例和最小角。重跑时仅尝试修整失败面的局部邻域。",
                             ("model",), ("model", "report"), (
        Field("region", "领区包围盒 [xmin, ymin, zmin, xmax, ymax, zmax]（0–1）", []),
        Field("max_edge_ratio", "允许的最长边与最短边比例", 10., 1., 1000.),
        Field("min_angle", "允许的最小面角（度）", 8., 0., 60.),
        Field("max_bad_fraction", "允许的异常面比例", .02, 0., 1.),
        Field("max_displacement", "局部修整的最大点偏移（模型单位）", .16, .000001, 100.),
    )),
    "mesh_sew": Tool("版片缝合", "SEW OR BRIDGE BOUNDARIES", "按指定点对焊接、按双侧弧长桥接，或补指定开口。输出焊接前后索引。", ("model",), ("model", "report"), (
        Field("pairs", "允许焊接的点对 [[点 A, 点 B], …]", []),
        Field("tolerance", "最大焊接距离（模型单位）", .001, 0, 1e6),
        Field("bridge_chains", "允许桥接的双侧点序 [[[A0, A1, …], [B0, B1, …]], …]（使用焊接前 ID）", []),
        Field("fill_loops", "允许补面的边界环 [[点 ID, …], …]（使用焊接前 ID）", []),
        Field("skip_if_empty", "未指定边界时保留输入", False),
    )),
    "mesh_midpoint": Tool("构造中面", "SURFACE MIDPOINT", "对点序与面序一致的内外层按比例插值。第二输入可选，单层时保留原位置。", ("model", "reference"), ("model",), (
        Field("weight", "参照层位置权重", .5, 0, 1),
    )),
    "mesh_project": Tool("局部投影", "LOCAL PROJECTION", "把选择的点投影到显式指定的参照面，并输出距离。超出距离时报告出错点。", ("model", "reference"), ("model", "report"), (
        Field("vertices", "源顶点 ID 列表", []),
        Field("faces", "允许投影的参照面 ID 列表", []),
        Field("max_distance", "最大投影距离（模型单位）", .01, 0, 1e6),
        Field("apply", "将选中点移到参照面（关闭时仅测量）", True),
    )),
    "mesh_relax": Tool("受限局部松弛", "LOCAL SURFACE RELAX", "局部拉普拉斯平滑，限制单点偏移，锁定邻域以外和可选的自由边。", ("model",), ("model", "report"), (
        Field("vertices", "允许移动的点 ID 列表", []),
        Field("iterations", "松弛次数", 8, 1, 200),
        Field("weight", "每次松弛强度", .2, 0, 1),
        Field("max_displacement", "最大点偏移（模型单位）", .001, 0, 1e6),
        Field("preserve_boundary", "锁定自由边", True),
        Field("check_intersections", "检查自交并在新增相交面时拒绝结果", True),
    )),
    "quad_remesh": Tool("Quad Remesh 四边面", "QUAD REMESH", "沿版片与材料方向布线，默认使用 Houdini。缺少 Houdini 时使用本地三角面配对。", ("model",), ("model",), (
        Field("target_count", "目标四边面数", 4500, 4, 1000000),
        Field("algorithm", "重拓扑算法", "quad_dominant", choices=("quad_dominant", "preserve_topology")),
        Field("preserve_feature_faces", "保留较小连通部件的三角密度上限（0 关闭）", 0, 0, 1000000),
        Field("feature_boundaries", "保护开放边界", True),
        Field("feature_edges", "需保留的特征边 [[点 A, 点 B], …]", []),
        Field("adaptive", "曲率自适应", False),
        Field("curvature_weight", "曲率引导权重", .12, 0, 10),
        Field("boundary_weight", "边界引导权重", 1.5, 0, 10),
        Field("field_smoothing", "Houdini 方向场平滑迭代次数", 15, 0, 100),
        Field("grain", "可选材料方向 [x, y, z]，空数组表示关闭", []),
        Field("guide_weight", "材料方向权重", .6, 0, 10),
    )),
    "mesh_fold": Tool("边缘内折", "ROUNDED EDGE RETURN", "沿指定自由边生成连续圆角与回折条带。输入绕序决定哪侧朝内。", ("model",), ("model", "report"), (
        Field("vertices", "依次相连的自由边顶点 ID", []),
        Field("closed", "闭合边界环", True),
        Field("width", "返回宽度（模型单位）", .01, .0000001, 1e6),
        Field("gap", "折回间隙（模型单位）", .002, .0000001, 1e6),
        Field("turn_rows", "圆角环数", 4, 2, 64),
        Field("return_rows", "返回环数", 2, 1, 64),
        Field("skip_if_empty", "未指定自由边时保留输入", False),
    )),
    "uv_layout": Tool("版片 UV", "UV UNWRAP & LAYOUT", "按指定边切缝展开，或重排已有 UV。保留点、面和面角顺序。", ("model",), ("model", "report"), (
        Field("mode", "操作模式", "unwrap", choices=("unwrap", "pack")),
        Field("seam_edges", "版片 UV 缝边 [[点 A, 点 B], …]", []),
        Field("use_source_charts", "沿匹配的源版片分界切 UV 缝", False),
        Field("method", "展开方法", "conformal", choices=("conformal", "harmonic")),
        Field("resolution", "贴图分辨率", "2048", choices=("512", "1024", "2048", "4096")),
        Field("padding", "岛间留边（像素）", 8, 0, 128),
        Field("min_child_uv_area", "细分子面 UV 三角的目标最小面积（0 关闭）", 0., 0., .01),
        Field("allow_natural_boundary", "空缝线列表时允许使用现有自由边", False),
    )),
    "uv_transfer": Tool("局部 UV 传递", "TRANSFER CORNER UV", "在已确认的同一版片内投影面角，用参照三角面的重心权重插值 UV。", ("model", "reference"), ("model", "report"), (
        Field("faces", "覆盖 UV 的源面 ID 列表", []),
        Field("reference_faces", "同版片参照面 ID 列表", []),
        Field("max_distance", "最大投影距离（模型单位）", .01, 0, 1e6),
    )),
    "mesh_orient": Tool("统一面绕序", "ORIENT POLYGONS", "传播相邻面绕序。用已辨认外侧的种子面指定对应连通域是否翻转。", ("model",), ("model",), (
        Field("flip_seed_faces", "需翻转的连通域代表面 ID（每域最多一个）", []),
    )),
    "mesh_subdivide": Tool("Catmull–Clark 细分", "CATMULL–CLARK", "使用 Catmull–Clark 与双线性面角 UV 细分。", ("model",), ("model",), (
        Field("iterations", "细分次数", 1, 1, 3),
        Field("shape_smoothing", "Catmull–Clark 几何平滑强度", 1., 0., 1.),
    )),
    "pose_separate": Tool("保点序分离姿态", "SEPARATE BIND POSE", "在指定点应用位移，沿相邻拓扑作平滑衰减。保持面绕序、UV 和材质分配。", ("model",), ("model",), (
        Field("offsets", '点 ID 到位移 {"0": [x, y, z]}（模型单位）', {}),
        Field("falloff_rings", "拓扑衰减环数", 3, 0, 64),
        Field("skip_if_empty", "未指定分离偏移时保留输入", False),
    )),
    "topology_compare": Tool("原生点面与属性校验", "NATIVE TOPOLOGY CHECK", "逐项比较顶点数、面顺序、绕序、面角 UV、面组和材质分配。", ("model", "reference"), ("model", "report")),
    "uv_inspect": Tool("UV 检查", "UV INSPECTION", "检查面角覆盖、边界、退化、岛内翻面，以及 UV 多边形的正面积重叠。", ("model",), ("model", "report"), (
        Field("area_tolerance", "允许的数值面积误差", .0000000001, 0, .01),
    )),
    "cloth_export": Tool(
        "导出服装网格", "CLOTH EXPORT · FBX / USD", "验收 Sim、Low、High 和可选 Bind，按预设导出分组 FBX 或网格 USD 并回读。",
        ("sim", "low", "high", "bind_sim", "bind_high", "raw", "attachment"), ("asset_files", "report"), (
            Field("format", "格式预设", "usd", choices=("usd", "fbx")),
            Field("asset_id", "资产 ID（留空时取 3d_raw 的父目录名）", ""),
            Field("structure_notes", "实际开口、翻折、保留部件及 attachment 意图", ""),
            Field("expected_sim_openings", "预期 sim 自由边界环数（-1 仅记录）", -1, -1, 1000),
            Field("expected_low_openings", "预期 low 自由边界环数（-1 仅记录）", -1, -1, 1000),
            Field("texture_directory", "USD 本地或 Nucleus 贴图目录（可选）", ""),
            Field("source_front_axis", "USD 原料正面轴（Y-up）", "", choices=("", "+Z", "-Z", "unknown")),
        ),
    ),
}

TOOLS["deformable_surface_check"] = Tool(
    "输入检查 · 柔体 FBX / USD", "DEFORMABLE SURFACE INPUT",
    "核对 High、三角 Sim、绑定姿态点序、法线、材质和贴图，并输出经验证的 USD 交付清单。",
    ("asset_source",), ("asset_files", "report"),
    (Field("relative_file", "相对 FBX / USD 文件（留空自动查找）", ""),),
)
TOOLS["usd_asset_convert"] = Tool(
    "USD Asset 转换", "USD ASSET CONVERSION", "将交付 USD 中的 Sim、High、绑定姿态和软连接转换为分层柔体资产。",
    ("asset_files",), ("asset_files", "report"),
    (Field("mode", "转换模式", "deformable_surface", choices=("deformable_surface",)),
     Field("body_name", "主体 Prim 名（留空沿用资产名）", ""),
     Field("material_labels", "源视觉材质名到材质语义的映射", {}),
     Field("physics_parameters", "Surface 物理参数（USD 完整属性名与值）", {})),
)
TOOLS["surface_physx"] = Tool(
    "添加 Surface PhysX", "SURFACE PHYSX", "读取已保存的 USDC，在运行目录生成带 PhysX 的 USDC 并回读。",
    ("asset_files",), ("asset_files", "report"),
    (Field("physics_parameters", "Surface 物理参数（USD 完整属性名与值）", {}),),
)
TOOLS["usd_delivery_readback"] = Tool(
    "读取已发布 USD", "PUBLISHED USD READBACK", "从 Write 的实际目标读取资产，检查内容和 USD 组合。",
    ("asset_files",), ("report",),
)
TOOLS["write"] = Tool(
    "Write 写出交付文件", "WRITE DELIVERY", "按上游文件清单发布到本地或 Nucleus，可增量、覆盖，或按 path 写入完整 USD 资产。",
    ("asset_files",), ("asset_files", "report"),
    (Field("destination", "目标目录", ""), Field("mode", "保存方式", "increment", choices=("increment", "overwrite", "intermediate", "path"))),
)

# Every cloth construction stage uses model/report ports and typed AI parameter inputs.
TOOLS.update({
    "cloth_regions": Tool("材料版片清单", "MATERIAL REGIONS", "按逐面角 UV、材质和实际邻接生成可复核的版片候选。", ("model",), ("model","report","images")),
    "cloth_select": Tool("分层与版片提取", "PANEL SELECTION", "按选定版片及接缝优先序构造分支表面。", ("model",), ("model","report"), (
        Field("panels","选取的材料版片（竞争缝优先序）",[]),)),
    "cloth_basis": Tool("缝合与基面", "CLOTH BASIS", "修补指定异常洞、缝合实测接缝并按需构造模拟中面。", ("model","reference"), ("model","report"), (
        Field("punctures","补片边界 ID",[]),Field("seams","接缝候选种子面对",[]),
        Field("middle_pairs","中面配对 [外层, 内层]",[]),Field("opening_count","结构预期开口数",0,0,10000))),
    "cloth_quads": Tool("材料方向四边面布线","VISUAL QUAD FLOW","依实测材料方向重拓扑并复核主体拓扑与开口。",("model",),("model","report"),(
        Field("target_count","主体目标面数",6500,50,250000), Field("guide_weight","材料方向权重",.7,0,3),
        Field("adaptive","曲率自适应",False))),
    "cloth_returns": Tool("边段内折制作","VISUAL EDGE RETURNS","沿每条指定边界制作或验证真实折回，记录修整候选和截面。",("model",),("model","report"),(
        Field("decisions","逐个边段的制作依据和参数",[]),)),
    "cloth_panel_uv": Tool("主体与内折版片 UV","PANEL AND RETURN UV","在最终点序上追踪源材料缝及环带切口，局部重算。",("model","reference","selection"),("model","report"),(
        Field("method","展开方式","conformal",choices=("conformal","harmonic")), Field("padding","UV 间距像素",8,1,64))),
    "cloth_align": Tool("Sim 与 Visual 结构对应","BRANCH ALIGNMENT","比较对应开口与两支外形，核对声明的绑定和软连接需求。",("model","reference"),("model","report"),(
        Field("needs_attachment","需要物理软连接",False),Field("max_offset","允许相配开口中心偏差（厘米）",5.,.01,1000))),
})
TOOLS.update({
    "cloth_sites": Tool("跨层接触测量","NONLOCAL CONTACT SITES","按当前 Sim 点序测量靠近但在拓扑上远离的顶点。",("model",),("model","report"),(
        Field("needs_bind","需要分离姿态",False),Field("needs_attachment","需要布料软连接",False))),
    "cloth_binding": Tool("Bind 分离姿态","SEPARATE LAYERS","按实测的两侧材料点复制并分离，核对原生点面序。",("model","selection"),("model","report"),(
        Field("required","需要分离",False),Field("site_ids","选中接触组",[]),Field("distance","两侧分离距离 cm",1.,.001,100),
        Field("rings","软选择范围",4,1,64),Field("sim","输入为 Sim",False))),
    "cloth_attachment": Tool("制作软连接点对","SOFT ATTACHMENT SITES","在最终 Sim 点序生成有依据的软连接输入，USD 导出时回读。",("model","selection"),("model","report"),(
        Field("required","需要软连接",False),Field("site_ids","连接的实测跨层位置",[]),
        Field("stiffness","有限刚度（N/m）",100.,.00001,1e9))),
})
BASE_TOOLS = (*GEOMETRY_TOOLS, *(kind for kind in TOOLS if kind != "omniPath"))
OPTIONAL_INPUTS = {"furniture_blockout":{"mechanism_plan"}, "garment_native_register":{"asset_files"}, "garment_native_jobs":{"pattern_plan","asset_files"}, "garment_design_input":{"text","image"}, "garment_pattern": {"asset_files"}, "garment_drape": {"image", "object"}, "garment_reference": {"text", "image"}, "furniture_intake": {"text", "image"}, "mesh_import": set(TOOLS["mesh_import"].inputs), "mesh_midpoint": {"reference"},
                   "cloth_export": CLOTH_EXPORT_OPTIONAL | {"raw"}}

"""Furniture art direction, constructive solid modeling and visual delivery."""
from pathlib import Path

from .graph import Graph

MESH_GENERATE_TEMPLATE = "meshGenerate"

ART_DIRECTION = """你是工业产品美术主创。依据用户文本和参考图建立可复用的美术设定书。
分项写清产品身份、使用情境、主次轮廓与负空间、尺度和比例、支撑和装配逻辑、正侧背识别点、
固定与未来可独立移动的视觉部件、转轴方向、接缝及开口。逐个数出可见的门盖、把手，记录相对宽高、凹入和凸出位置、轮廓识别点与材质分区。
明确区分可观察事实、用户指定尺寸、由单视图推定的背面与尺度。缺失项给出一致且可修改的设计假设。
如收到校正立面，数出横贯整个正面的板缝、把手及其在各自前板的位置。区分门板外缘与其内部凹槽的边。优先记录测得的宽深高比例，再推定真实尺寸。\n按「设计意图」「参考证据与推定」「尺度与各向轮廓」「部件、装配与净空」「色材与表面」「验收重点」六个 Markdown 小节输出，
使后续评审能追溯每个设计决定。以米、Z 向上、正面 -Y、地面 Z=0 为约定。只定义美术部件。"""

CAD_DESIGN = """你是工业建模师，将设定书落实为可重新生成的 CAD 配方 design。只返回 JSON 数据。
若收到 previous_plan，根据失败零件 ID 修订上一版配方，保留无关部件的名称、外形和装配位置。
设计范围为带活动部件的硬表面资产，也包括独立合页五金。依据参考辨认框芯门、镶板、台面收边、立柱、开放层与离地支承等实际特征，按外形和装配关系分件。保留功能性开口、内部深度、支撑、把手、分件缝、
材质分界及轮廓层次。相邻固定件可贴面，禁止实体相互穿透。打开空间用减法或板件围合。
采用米、Z up、正面 -Y、底面 Z=0。声明 asset_id、size_m（整机宽深高）、materials、parts、clearances。
所有 id 使用小写英文标识符。materials 是按材质 id 索引的对象，各项字段 color（#RRGGBB）、
roughness、metallic（0 到 1）、finish（plain/wood/brushed/woven/stone/lacquer）。parts 是列表，每个元素的字段：
id、owner（一起运动/编辑的装配组 id）、material（材质 id）、origin_m（零件局部原点在装配中的 XYZ）、
solids（顺序布尔运算列表）。可按木纹或拉丝方向设置每件 uv_rotation_deg，uv_tile_m 指贴图重复周期（米，默认 0.32）。首项 op=add，其余 add/cut。每项 shape=box/cylinder/ellipsoid、
size_m 为自身局部 XYZ 外尺寸，center_m 为相对零件原点的 XYZ 平移，可选 rotation_deg 是 XYZ 欧拉角。
圆柱沿本地 Z，旋转前三轴确定椭圆截面与高度。盒体可给 bevel_m 小于最短边之半作为精模圆角。
对穿切刀在两端伸出原体。每个零件构成一个连通水密实体，拆分装饰件并给稳定 id，避免孤立或悬空。
clearances 为数组，每项 a、b 是不同零件 id，min_m 为必须保证的正间隙。按实际功能选取，
如门边和固定侧框、抽屉和开口、把手和邻近面。活动件和机身应独立 owner。结构接触处不要求净空。
门盖和机身围合空间需要实厚和内表面。独立合页按叶片、卷节和轴销建模，整机只建有证据的可见部件。白模是探索结构的简化几何。精模可在各件 solids 之后追加 detail_solids（同一布尔语法，如凹槽、安装孔）；保持白模的部件 ID 和装配位置。只生成视觉几何。
有可推拉或旋开的部件时，sweeps 给出几何姿态抽查清单：owner、pivot_m（世界坐标）、turn_deg（XYZ 总旋转角）、
可选 slide_m（世界坐标总平移）。选择与实际开口一致的方向，旋转件只用一个轴。这些参数仅供离线采样净空。
设计整机、支承件必须有明确装配关系，可用同一零件内加法连接，几何间允许贴合。"""


CASEWORK = """矩形前开柜体优先使用以下紧凑配方，系统负责组装和净空计算，此时省略通用 parts、sweeps 等字段。
design 的字段为 asset_id、size_m（含把手的宽深高）、casework。casework 内字段：full_front（是否闭合整幅立面，开放格为 false）、
wall_m（壳板厚）、door_m（前板厚）、gap_m（实际缝宽）、pull_depth_m（把手凸出量，有把手需大于零）、
fronts（前板列表，每项 id、rect=[左,下,右,上]，按正视图从左下至右上的 0..1 比例划分，门缝自动留出）。
每项 front 给 role=door/drawer/fixed（固定控制区随壳体编辑）、inset_border_m、inset_depth_m（平板均为 0），pull=horizontal/vertical/none。
有把手时给 pull_xy=[x,z]（在本门板内按左下原点归一化）、pull_length_m、pull_diameter_m。
casework 材质槽用 body_slot、front_slot、pull_slot 三个小写英文 ID，按实际观察可共用。
该配方适用于单个有背板的前开口壳体、齐平门板和桥式把手，否则使用通用 parts 配方。
优先采用已测宽深高比例；用校正立面读出板缝、边框尺寸占比与把手长度/位置。将从图顶往下量的把手坐标换算成门板左下原点。圆角与杆径应小于板厚和凸出量。总尺寸未知时明确假设。不要把凹面当作通孔。"""


HOUSING_DESIGN = """从参考图选一种结构配方，输出 design。优先匹配 casework（前开柜、双开门冰箱等）、
lidded（上开箱、工具箱、带翻盖垃圾桶）、display（无底座的便携显示仪表），其他使用自由造型 parts。
紧凑配方仅输出 asset_id、size_m=[总宽,总深,总高]（米）、所选结构对象三个字段。包括前缘把手和最大凸出。
lidded 字段全部必填：seam_height（箱盖接缝占总高比例）、slope_drop（斜盖前低后高的落差占盖高比例，平盖为0）、
roof=single/gable（单坡或前后双坡），top_panels（平盖可见模压凹面，布尔）、flap（斜盖上的独立翻板，布尔）、carry_width（前侧提把宽度占箱宽比例，无提把为0）、latches（前侧搭扣数0–4）、
corner_radius（平面转角半径占较短水平边比例0.002–0.22）。
display 字段全部必填：screen_width（屏宽/整机宽）、screen_height（屏高/整机高）、screen_bottom（屏幕下沿/整机高）、
rear_handle（可见背撑提把，布尔）、back_pack（可见后凸电子舱，布尔）、lean_deg（屏面向后倾角 0..25 度）、corner_radius（圆角半径占正面短边比例0.01–0.22）、buttons（屏幕下方按钮数0–16）、knob（是否有凸出旋钮，布尔）。
选择看的是开口朝向。手提工具箱的锁扣和提手在窄侧，整个宽盖朝上掀开，必须用 lidded，即使文字称它为门盖。
例如工具箱的 design 形如 {"asset_id":"carry_case","size_m":[宽,深,高],"lidded":{"seam_height":0.5,"slope_drop":0,"roof":"single","flap":false,"top_panels":true,"carry_width":0.35,"latches":2,"corner_radius":0.08}}，数值按原图修订。
前开冰箱应按图计入上端固定操作区、门板与下抽屉。图中没有的细节无需添加。
识图设定书和校正立面供交叉核对。长边出现在门板内部是框芯凹槽，保留其实际边框宽度和非零深度；
闭合柜整面应由门、固定面板或开放格按照片覆盖。区分同色同材槽与不同表面。"""

def mesh_generate_template(*, pose_study=True):
    g = Graph(MESH_GENERATE_TEMPLATE)
    g.category = "rigid"
    g.budget_usd = 2.0

    def add(kind, name, x, y=0, **params):
        if kind in ("ai_recognize", "ai_validate"):
            params.update(api_profile="sol_high", model="gpt-6.2-sol", effort="high")
        n = g.add(kind, x, y, **params)
        n.name = name
        return n

    text = add("text_input", "产品描述与尺寸（可选）", 0, text="")
    image = add("image_input", "产品参考图（可选）", 0, 370)
    intake = add("furniture_intake", "建档 · 原图与可测立面", 400, measure_elevation=True)
    brief = add("ai_recognize", "识图 · 结构与材质分区", 800,
                instruction=ART_DIRECTION, outputs={"brief": "text"})
    cad = add("ai_recognize", "结构设计 · 分件、尺寸与精修特征", 1260,
              instruction=CAD_DESIGN + "\n" + CASEWORK + "\n" + HOUSING_DESIGN, outputs={"design": "object"}, retain_previous_plan=True)
    block = add("furniture_blockout", "结构白模 · 体块与装配净空", 1720)
    visual = add("mesh_preview", "白模预览", 1720, 300)
    review = add("ai_validate", "对照原图 · 白模结构评审", 2170,
                 instruction="第一张图是白模多视图，后续图为输入参考。核对主轮廓、门盖和把手数量与位置、"
                             "活动件归属及实测报告。凹槽、浅浮雕、倒角等 detail_solids 在精模时生成。"
                             "单图尺度和不可见面是推定。发现结构错误时指出部件 ID 和修订方向，repair 选「修订分件与尺寸」。",
                 recovery_points={"修订分件与尺寸": cad.id}, retry_attempts=3)
    quad = add("furniture_retopo", "精模 · 保留分件并细化轮廓", 2620)
    quad_view = add("mesh_preview", "精模预览", 2620, 320)
    uv = add("furniture_unwrap", "UV · 按件展开", 3080)
    final = add("furniture_publish", "Visual Mesh · 默认材质分区与回读", 3540,
                surface_mode="placeholder")
    result = add("mesh_preview", "成品几何预览", 3540, 320)
    begin, end = g.nodes["begin"], g.nodes["end"]
    begin.x, begin.y, end.x = 0, -200, 4000
    chain = [begin, intake, brief, cad, block, review, quad, uv, final, end]
    for left, right in zip(chain, chain[1:]):
        g.connect(left.id, "exec", right.id, "exec")
    for source, output, target, port in (
        (text, "text", intake, "text"), (image, "images", intake, "image"),
        (intake, "text", brief, "text"), (intake, "images", brief, "images"),
        (brief, "brief", cad, "text"), (intake, "images", cad, "images"),
        (cad, "design", block, "object"), (brief, "brief", block, "text"),
        (intake, "asset_files", block, "asset_files"), (block, "report", review, "report"),
        (block, "images", review, "images"), (brief, "brief", review, "text"),
        (block, "asset_files", quad, "asset_files"), (review, "validation", quad, "report"),
        (quad, "asset_files", uv, "asset_files"), (uv, "asset_files", final, "asset_files"),
    ):
        g.connect(source.id, output, target.id, port)
    for owner, viewer in ((block, visual), (quad, quad_view), (final, result)):
        g.attach_view(owner.id, viewer.id)
    for name, color, nodes in (
        ("素材与识图", "#688595", [text, image, intake, brief]),
        ("结构探索与原图评审", "#9a795e", [cad, block, visual, review]),
        ("精模与四边面重拓扑", "#688a94", [quad, quad_view]),
        ("UV 与 Visual Mesh 交付", "#719583", [uv, final, result]),
    ):
        g.set_group(name, color, [n.id for n in nodes])
    skill = Path(__file__).resolve().parent / "resources/furniture/skills/furniture-hard-surface/SKILL.md"
    for node in (cad, review):
        node.params["skill_files"] = [str(skill)]
    if pose_study:
        from .tripo import GARMENT_PART_OPTIONS
        start_x = cad.x
        for node in g.nodes.values():
            if node.x>=start_x:
                node.x+=1880
        brief.params["instruction"] += (
            "\n分析闭合与完全展开这两个端点。记录铰链数量、轴向及活动/固定叶片，"
            "卡扣是否存在、可见的卡舌/扣座和解扣方向，给出可见事实和遮挡处假设。"
            "优先真实开盖照片，推定的内腔和最大展开角度单独标记。两张图例以这份设定书为输入，写明共用的镜头、外形比例、凹凸压纹、扣件坐标和颜色，分别详述闭合与展开外观。")
        closed = add("image_generate","图例 · 完全闭合",1230,-160,
                     prompt="依据原始产品和设定书绘制一张完全关闭并扣紧的同款产品图。单物体、无文字、三分之四视角、干净背景。"
                            "保留壳体比例、轴侧、全部搭扣和提手孔。",mode="text",model="gpt-image-2",quality="medium")
        opened = add("image_generate","图例 · 完全展开并解扣",1230,260,
                     prompt="绘制同一物件完全展开的单幅产品结构图。沿设定书指定的轴旋转至合理终点，"
                            "卡舌先释放，表现卷节、轴销、内腔及扣座。保持外壳身份、零件数、材质和尺度。"
                            "有真实展开照片时优先遵循。单物体、无文字，避免遮挡连接处。",mode="text",model="gpt-image-2",quality="medium")
        cloud=add("tripo","Tripo · 闭合姿态原模",1690,-160,operation="image-to-model",
                  options={"image-to-model":dict(GARMENT_PART_OPTIONS)})
        raw=add("furniture_raw_study","原模 · 原生分件检查与水密修复",2160)
        analysis = add("ai_recognize","AI 复核 · 内部结构与铰链卡扣",2650,
                       outputs={"analysis":"text","requirements":"object"},
                       instruction="综合设定书、全部用户原始图、闭合与完全展开推定图，以及最后的 Tripo 方向图。"
                                   "输出 analysis，逐条说明可观察证据、推断、固定/运动所有者、转轴、配合间隙、"
                                   "解扣和开到终点的顺序、推定内腔布局，标识视图冲突。"
                                   "另输出 requirements 对象，hinges 为实际铰接位置总数（0..16），"
                                   "snaps 为自动卡扣对数（0..8），evidence 为文字，分别说明依据与不确定性。"
                                   "铰接箱至少一个轴位，成对搭扣计两个；数轴位不要数卷节。"
                                   "有门但门铰被遮挡时推断合理轴位并标明，抽屉、无扣器物允许为零。"
                                   "在 analysis 重复准确数量，作为下一阶段配方约束。")
        cad.name="结构设计 · 原模分件与机构配方"
        cad.params["instruction"] += (
            "\n本轮图像顺序为用户的所有原图、生成的闭合图、生成的展开图、Tripo 模型的原生方向图。"
            "有冲突以原图为准。把已观察的结构和由图例推定的结构分别写明。"
            "所有配方额外返回顶层 raw_front（+X/-X/+Z/-Z，选方向图中产品的正面）。"
            "lidded 内强制给 mechanism={hinges:1..4,open_deg:45..180,interior:plain/ribs/tool_tray,evidence:文字}；"
            "hinges 为同轴铰位数、latches 是卡扣对数，按器型判断；无锁盖用 0。卡舌随基座、扣座随盖解扣后开启。"
            "工具箱参考展开图选择内托，真实照片优先。tool_tray 必给 mechanism.wells 数组（1–16 个），每槽用 xy 表示托盘归一化中心、wh 表示宽深比，depth 为槽深与托厚之比 0.12..0.85，shape=rect/oval；边缘留 .03。其他配方额外给 raw_skin_parts 列出用于承接原模外表的实际外壳零件 ID，"
            "并在需要铰链/卡扣的通用 parts 中明确列出轴销、卷节、钩舌、扣座及归属、间隙和扫掠。"
            "带侧铰的门柜若需要五金使用通用 parts，不能用只生成板件的 casework。"
            "通用机构配方另给 mechanism={hinges:[{fixed:[固定卷节ID],moving:活动卷节ID,pin:轴销ID}],"
            "snaps:[{tongue:卡舌ID,keeper:扣座ID}]}。每个活动组给 sweeps 单轴旋转，盖门的 "
            "released_owners 数组列出已先行解扣的卡舌 owner。无机构时无需 mechanism。")
        review.params["instruction"] += (" 对照实拍和两张推定图例。逐项按结构报告核对轴销、固定与活动卷节、"
                                        "钩舌扣座、未解扣保持、解扣和完全打开后的间隙、内腔推定。")
        block.name="原模分区与机构白模 · 铰链、卡扣及开盖验收"
        quad.name="按件四边面化 · 保留轴孔与扣合面"
        g.edges=[e for e in g.edges if not (e.target==cad.id and e.input in ("exec","images"))]
        for node in (closed,opened):
            g.connect(brief.id,"exec",node.id,"exec")
            g.connect(brief.id,"brief",node.id,"text")
        for a,port,b,inp in [
            (closed,"exec",cloud,"exec"),(closed,"images",cloud,"images"),
            (cloud,"exec",raw,"exec"),(opened,"exec",raw,"exec"),
            (intake,"asset_files",raw,"asset_files"),(closed,"images",raw,"closed_image"),
            (opened,"images",raw,"open_image"),(cloud,"model",raw,"model"),
            (raw,"images",analysis,"images"),(raw,"report",analysis,"report"),(brief,"brief",analysis,"text"),
            (raw,"exec",analysis,"exec"),(analysis,"exec",cad,"exec"),(analysis,"analysis",cad,"text"),
            (analysis,"requirements",block,"mechanism_plan"),(raw,"images",cad,"images"),(raw,"report",cad,"report"),
            (raw,"asset_files",block,"asset_files")]:
            g.connect(a.id,port,b.id,inp,replace=True)
        g.set_group("双姿态图例与原始网格","#776e93",[n.id for n in (closed,opened,cloud,raw,analysis)])
        add_p2_branch(g)
    return g


def add_p2_branch(graph):
    from .tripo import P2_MULTIVIEW_OPTIONS

    image = next(n for n in graph.nodes.values() if n.kind == "image_input")
    intake = next(n for n in graph.nodes.values() if n.kind == "furniture_intake")
    y = max(n.y for n in graph.nodes.values()) + 460
    branch = graph.add("exec_switch", 0, y, condition=True,
                       true_label="P2 四视图", false_label="原机构流程")
    branch.name = "生成路线 · P2 四视图 / 原机构"
    views = graph.add("tripo", 450, y, operation="image-to-multiview")
    views.name = "图生图 · 正左背右四视图"
    model = graph.add("tripo", 950, y, operation="multiview-to-model",
                      options={"multiview-to-model": dict(P2_MULTIVIEW_OPTIONS)})
    model.name = "Tripo P2 · 三角面与贴图（+X 正面）"
    graph.connect("begin", "exec", branch.id, "exec")
    graph.edges = [e for e in graph.edges if (e.source, e.target, e.input) != ("begin", intake.id, "exec")]
    graph.connect(branch.id, "exec_false", intake.id, "exec")
    graph.connect(branch.id, "exec_true", views.id, "exec")
    graph.connect(image.id, "images", views.id, "images")
    graph.connect(views.id, "exec", model.id, "exec")
    graph.connect(views.id, "task_id", model.id, "task_id")
    finish = graph.add("tripo_visual_export", 1450, y)
    graph.connect(model.id, "exec", finish.id, "exec")
    graph.connect(model.id, "model", finish.id, "model")
    graph.connect(finish.id, "exec", "end", "exec")
    graph.set_group("四视图 · P2 原生低模", "#578a80", [branch.id, views.id, model.id, finish.id])
    return model

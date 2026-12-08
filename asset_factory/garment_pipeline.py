"""Surface garment templates for native whole-garment and panel-based detail."""

from .graph import Graph
from .tripo import GARMENT_PART_OPTIONS

GARMENT_TEMPLATE = "garmentRaw"
NATIVE_GARMENT_TEMPLATE = "garmentRawNative"


PATTERN_BRIEF = """
你是整个 Surface 服装流程唯一的规划师。根据文字、参考图、比例报告和 GarmentCode 参数目录，
输出 plan（打版与缝制）、detail（逐片 Tripo 外观任务）、flounce（独立斜荷叶片结构）三个对象。
原图编号从 1 开始，坐标为整个原图的比例，左上 (0,0)，右下 (1,1)。每个来源给两张同图，前一张无标尺供结构确认，后一张有标尺供取框。两张共享来源编号。
优先用户尺寸，区分直接可见与推测，描述要保留的真实开口、领袖、腰头、袋数、前后左右不对称。
先用无标尺照片确认领座、翻领、V领外层、门襟和袖口是否各自独立，避免把叠层领误识别成单纯无领。只有一个真实来源就只记录一个视角。

plan 字段：
name（小写英文及下划线），color（#RRGGBB），fabric（light/medium/heavy），front_open（上衣前中从领到摆全开），
observed、assumptions、unmodeled（各为字符串数组），body_length_cm（厘米，从肩顶或腰口到下摆/裤脚），
neck_cm（上衣领窝预计缝线周长，32–130 cm，无领窝填 null），placket_cm（只用于局部短门襟，0–40 cm）。
从领到摆全开的拉链上衣，front_open=true、placket_cm=0、buttons=0；全长拉链的长度不能填进短门襟。
全长纽扣衬衫使用 front_open=true、placket_cm=0 和可见扣数。另用 plan.buttoned 标明照片里门襟是否扣合，无法判断则省略。
buttons（门襟圆扣数 0–8），parameters（扁平键值对象，键和值仅从目录选，省略的参数采用默认）。
parameters 必含 meta.upper、meta.bottom、meta.wb，未用填 null。宽松量、领袖、腰头、裤腿或裙摆按原图。
有袖上装必须明确给 sleeve.sleeveless=false、sleeve.length、sleeve.end_width、sleeve.sleeve_angle。
sleeve.end_width 是相对宽度（从目录取比例值）。sleeve.length 是手臂长度的比例，长袖通常 0.9–1.05，默认 0.3 是短袖。sleeve.sleeve_angle 取纸样常用缝制角度。
原图的穿着姿态由已缝底模对位，几何对照后才输出展开的 A-pose。
有独立立领、翻领或帽子必须选 collar.component.style 和对应可用尺寸。立领建议 Turtle 与 collar.component.depth。
看到上衣衣身盖在独立收口带上时，在上装纸样选 meta.wb=StraightWB，按可见带高和围度给 waistband.width 与 waistband.waist。立起领座同时有翻下的领叶时，选 SimpleLapel 和 lapel_standing=true，并给 plan.turn_down_leaf=true 以裁出、缝合独立翻领外片。分别检查外层 V 领、内翻领、领尖及短门襟，缺少可生成层时在 unmodeled 中列明。
先比较肩、袖口、下摆在照片中的高度。袖管堆褶与袖口止于前臂同时可见时，按可见穿着长度规划七分袖，把堆褶留给袖片细节。
如果袖口有独立束带，判断袖口纸样是否适合 CuffBand。按目录估计合理 cuff_len。
纸样只造实际存在的结构。拉链线、斜插袋、无法定位的叠层记录在 unmodeled，不能改成胸前贴袋。
独立下装 front_open=false、placket_cm=0、buttons=0，拉链、腰扣及叠层写入 unmodeled。
pockets 为贴袋数组，左右各最多一只。每项含 location（chest 或 thigh_side）、side（wearer_left 或
wearer_right）、width_cm（胸袋 4–18，裤袋 4–24）、height_cm（胸袋 4–20，裤袋 4–30）、tip_cm（0–4）、
flap_cm（无盖填 0，有盖不高于 10 或半个袋高）、top_fraction（0.12–0.62）。逐一核对胸袋和大腿侧袋的袋口、袋底形状及独立盖片，每个可定位的外贴袋都应出现在 plan.pockets。单侧可见的袋子不要镜像补全。斜插袋单列为未覆盖结构。
可选 trim_colors 只允许对 collar/waistband/pocket/flap/placket/button/cuff 指定 #RRGGBB。
estimated depth 属跨款推定，侧面存在时以侧面原图为准。不可归类时 plan={"unsupported":"原因"}。

顶层严格只返回 plan、detail、flounce。pockets 放在 plan 内。
""".strip()

PANEL_DETAIL = """
detail 必须包含 cuff_section、source_views、pieces、reason 四个字段。每张原图一个视角 front/back/left/right/unknown，
单张正面原图写成 "source_views":[{"source":1,"view":"front"}]。
left 是从模型的负 X 看，right 是从正 X 看。未知或明显斜拍的图用 unknown，不从该图派发任务。
pieces 每项包含 panel（真实版片标签）、source（原图编号）、box（紧贴完整可见版片的 [左,上,右,下]）、
feature（可见褶皱、鼓起或边缘细节的简述）。每张版片只选最有证据的一张图。无需加强或无法完整取图的片留给底模。
上装左/右按穿着者命名，正面照片中画面左对应穿者右。right_ftorso 和 right_sleeve_f 必须在正面图画面左边。
袖片框要从袖山覆盖到袖口缝，不能只框袖口或只框半截手臂。常用有效版片名：
right_ftorso、left_ftorso、right_btorso、left_btorso；right_sleeve_f、left_sleeve_f、
right_sleeve_b、left_sleeve_b；right_collar_front、left_collar_front、right_collar_back、left_collar_back；
sl_right_cuff_f、sl_left_cuff_f、sl_right_cuff_b、sl_left_cuff_b；pant_f_l、pant_f_r、pant_b_l、pant_b_r；
wb_front、wb_back；skirt_front、skirt_back；chest_pocket_wearer_left/right、thigh_side_pocket_wearer_left/right，
帽子使用 left_hood、right_hood，身长从肩顶量到下摆，单独估计帽高。
袋盖在完整袋名后附 _flap。可选择现有纸样的其他实际标签，不能给整衣或任意图像片段编造标签。
同一道褶只交给能完整覆盖它的一个版片。几何细节由 Tripo 一次写入，缝线、版片拓扑与 UV 来自底模。
reason 记录分片依据及验收关注点；证据不足时 pieces=[]。
""".strip()

SECTION_AND_FLOUNCE = """
detail.cuff_section 填 supported（穿着或隐形人台上撑起的独立筒状束口）、flat（平铺或折叠）或 unknown。
按原图分别核对正、侧、背视角。袖口在正面看成细线可能是沿开口平面观看；不能把投影短轴直接当作纸样宽度。
侧视缺失时把截面深度列入 plan.assumptions。推测视图仅用于理解，不能登记为真实来图。
在 reason 指明袖口截面、袖管褶皱疏密和领片层次各自有什么图像依据。

flounce 仅表示能看见斜向缝边和悬空自由下缘的独立前裙荷叶片。无证据时 {"visible":false}。
斜向拼缝与裙身下摆分别观察，依主体下摆两端高度判断是否使用不对称裙版。
有证据时 visible=true，给 left_depth/right_depth（正视图左右端上缝距腰顶除以裙高，0.08–0.68）、
drop（自由边平均垂距除以裙高，0.08–0.4）和 evidence。有可靠细节时可在 pieces 选 front_flounce。
""".strip()


PATTERN_PLANNER = "\n".join((PATTERN_BRIEF, PANEL_DETAIL, SECTION_AND_FLOUNCE))
NATIVE_PLANNER = "\n".join((
    PATTERN_BRIEF.split("plan 字段：", 1)[1].split("顶层严格只返回", 1)[0]
                 .replace("原图的穿着姿态由已缝底模对位，几何对照后才输出展开的 A-pose。", "")
                 .replace("把堆褶留给袖片细节", "把堆褶列为整衣验收重点"),
    """你是本产线唯一的规划师。只返回 plan 和 detail 两个对象。
plan 使用以上 GarmentCode 字段生成二维裁片及缝线参考。所有 pockets 均在 plan 内。
不能归入胸袋或裤侧贴袋的外袋写入 plan.unmodeled，保留其在原图上的位置和形状。
detail 含 source_views 和 reason。每个原图来源提供干净图和标尺图各一张，两张共享一个编号。
每个来源仅标一次，例如 {"source":1,"view":"front"}。方向限 front/back/left/right/unknown。
reason 记录帽口、翻领、门襟、袋口、褶皱或下缘等有证据的验收重点。
最终可见成衣从整件服装原图直接建模一次，保留原生几何和 UV，姿态调整在原模对照之后。""",
))


def garment_raw_template():
    return _garment_template(False)


def garment_native_template():
    return _garment_template(True)


def _garment_template(native):
    g = Graph(NATIVE_GARMENT_TEMPLATE if native else GARMENT_TEMPLATE)
    g.budget_usd = 2.0

    def add(kind, name, x, y, **params):
        node = g.add(kind, x, y, **params)
        node.name = name
        return node

    text = add("text_input", "服装描述（可选）", 0, 40, text="")
    image = add("image_input", "服装参考图（可多视图）", 0, 350)
    intake = add("garment_reference", "读取原图与打版参数", 390, 105)
    branch = add("exec_switch", "已有参考图", 780, -225)
    generate = add(
        "image_generate",
        "文字生成服装参考图",
        1160,
        -225,
        mode="text",
        prompt="Single garment, front view, on an invisible mannequin in the requested pose, neutral background.",
    )
    choose = add("switch", "使用输入图或生成图", 1540, 105, datatype="image")
    grid = add(
        "garment_coordinate_reference",
        "参考图坐标尺",
        1910,
        105,
        panel_candidates=False,
        include_clean=True,
    )
    proportions = add("garment_proportions", "实测轮廓与宽厚比", 1910, 480)
    planner = add(
        "ai_recognize",
        "AI 总体规划 · 版型、缝制与细节",
        2290,
        105,
        api_profile="",
        model="gpt-4.1-mini",
        instruction=NATIVE_PLANNER if native else PATTERN_PLANNER,
        outputs={"plan": "object", "detail": "object"} if native else {"plan": "object", "detail": "object", "flounce": "object"},
    )
    pattern = add("garment_pattern", "二维打版 · 裁片与缝线", 2700, 105)
    if native:
        pattern.params["sewing_reference"] = True
        pattern.name = "二维纸样与缝线 · 制作参考"
        pattern.y = 510
        jobs = add("garment_native_jobs", "整衣任务 · 原图与多视角", 3920, 105, whole_from_pattern=True)
        loop = add("foreach", "执行整衣任务（每件一次）", 4340, 105)
        ref = add("garment_native_reference", "读取整件服装视图", 4750, -260)
        tripo = add("tripo", "Tripo · 整衣原生细节", 5150, -260, operation="image-to-model",
                    options={"image-to-model": dict(GARMENT_PART_OPTIONS)})
        handoff = add("garment_panel_result", "核对整衣网格与任务 ID", 5550, -260)
        assemble = add("garment_native_register", "细节模型 · 原生 UV 与空材质", 5550, 105)
    else:
        drape = add("garment_drape", "缝合底模 · 袖口保护", 3080, 105, fit_reference=True)
        flounce = add("garment_flounce", "成衣结构 · 独立荷叶片", 3460, 105, base_only=True)
        catalog = add("garment_panel_catalog", "实测版片索引与可见面", 4220, 105)
        jobs = add(
            "garment_panel_jobs",
            "隔离参考图 · 逐片细节任务",
            4600,
            105,
            from_pattern_plan=True,
        )
        loop = add("foreach", "ForEach · 逐版片调用 Tripo", 4980, 105)
        ref = add("garment_panel_image", "读取当前版片参考", 5370, -250)
        tripo = add(
            "tripo",
            "Tripo · 当前版片的三维细节",
            5750,
            -250,
            operation="image-to-model",
            options={"image-to-model": dict(GARMENT_PART_OPTIONS)},
        )
        handoff = add("garment_panel_result", "确认并输出 Tripo 版片", 6140, -250)
        assemble = add(
            "garment_panel_assemble",
            "回贴细节 · 原缝线、UV 与空材质",
            6170,
            105,
            preserve_pattern=True,
        )
    benchmark = add("garment_benchmark", "验收 · 同款原模几何对照", 6570, 105)
    apose = None if native else add("garment_pattern_apose", "验收后 · A-pose 与袖口展开", 6960, 105)
    clear = add("garment_clearance", "校验后 · 裤腿与吊坠间隙", 7350, 105)
    if native:
        clear.name = "验收后 · 袖姿及裤腿、吊坠间隙"
        benchmark.x, clear.x = 5980, 6400
    preview = add("mesh_preview", "原始服装预览", 7350, 500)
    begin, end = g.nodes["begin"], g.nodes["end"]
    begin.x, begin.y = 0, -225
    end.x, end.y = 7730, 105
    if native:
        end.x = 6820
        preview.x = clear.x
    edges = [
        (begin, "exec", intake, "exec"),
        (text, "text", intake, "text"),
        (image, "images", intake, "image"),
        (intake, "exec", branch, "exec"),
        (intake, "boolean", branch, "condition"),
        (branch, "exec_false", generate, "exec"),
        (intake, "text", generate, "text"),
        (intake, "boolean", choose, "condition"),
        (image, "images", choose, "true"),
        (generate, "images", choose, "false"),
        (choose, "value", grid, "images"),
        (choose, "value", proportions, "image"),
        (grid, "images", planner, "images"),
        (intake, "exec", planner, "exec"),
        (intake, "document", planner, "document"),
        (text, "text", planner, "text"),
        (proportions, "report", planner, "report"),
        (planner, "exec", pattern, "exec"),
        (planner, "plan", pattern, "object"),
    ]
    if native:
        edges.extend([
            (planner, "exec", jobs, "exec"), (planner, "plan", jobs, "pattern_plan"),
            (planner, "detail", jobs, "object"), (choose, "value", jobs, "images"),
            (ref, "object", tripo, "reference_plan"),
            (pattern, "asset_files", assemble, "asset_files"),
            (choose, "value", benchmark, "images"),
            (assemble, "exec", benchmark, "exec"), (assemble, "model", benchmark, "model"),
            (assemble, "report", benchmark, "report"),
            (benchmark, "exec", clear, "exec"), (benchmark, "report", clear, "report"),
            (assemble, "model", clear, "model"), (assemble, "asset_files", clear, "asset_files"),
        ])
    else:
        edges.extend([
            (pattern, "exec", drape, "exec"),
            (pattern, "asset_files", drape, "asset_files"),
            (choose, "value", drape, "image"),
            (planner, "detail", drape, "object"),
            (planner, "flounce", flounce, "object"),
            *(
                (drape, port, flounce, port)
                for port in ("exec", "model", "asset_files", "images", "report")
            ),
            (flounce, "exec", catalog, "exec"),
            (flounce, "model", catalog, "model"),
            (flounce, "asset_files", catalog, "asset_files"),
            (choose, "value", catalog, "images"),
            (catalog, "exec", jobs, "exec"),
            (catalog, "report", jobs, "report"),
            (planner, "detail", jobs, "object"),
            (flounce, "model", jobs, "model"),
            (choose, "value", jobs, "images"),
            *(
                (flounce, port, assemble, port)
                for port in ("model", "asset_files", "images", "report")
            ),
            *(
                (assemble, port, benchmark, port)
                for port in ("exec", "model", "images", "report")
            ),
            (benchmark, "exec", apose, "exec"),
            (benchmark, "report", apose, "report"),
            (assemble, "model", apose, "model"),
            (assemble, "asset_files", apose, "asset_files"),
            *(
                (apose, port, clear, port)
                for port in ("exec", "model", "asset_files", "report")
            ),
        ])
    edges.extend([
        (jobs, "exec", loop, "exec"),
        (jobs, "asset_source", loop, "array"),
        (loop, "exec", ref, "exec"),
        (loop, "array_element", ref, "file_path"),
        (ref, "images", tripo, "images"),
        (ref, "exec", tripo, "exec"),
        (tripo, "exec", handoff, "exec"),
        (tripo, "model", handoff, "model"),
        (loop, "completed", assemble, "exec"),
        (loop, "work_items", assemble, "work_items"),
        (jobs, "object", assemble, "object"),
        (clear, "exec", end, "exec"),
    ])
    for source, out, target, inlet in edges:
        g.connect(source.id, out, target.id, inlet)
    g.attach_view(clear.id, preview.id)
    for title, members in (
        (
            "参考图与总体规划",
            (text, image, intake, branch, generate, choose, grid, proportions, planner),
        ),
        ("二维纸样与缝线" if native else "二维打版、缝线与成衣底模",
         (pattern,) if native else (pattern, drape, flounce, catalog)),
        ("整衣原生细节建模" if native else "ForEach · Tripo 逐片建模与回贴", (jobs, loop, ref, tripo, handoff, assemble)),
        ("对照校验与交付", (benchmark, clear, preview) if native else (benchmark, apose, clear, preview)),
    ):
        g.set_group(title, "#688a94", [node.id for node in members])
    return g


TRIPO_GARMENT_TEMPLATE = "garmentTripo"


def garment_tripo_template():
    from .tripo import GARMENT_DETAIL_OPTIONS

    g = Graph(TRIPO_GARMENT_TEMPLATE)
    g.budget_usd = 0.60
    image = g.add("image_input", 0, 160)
    image.name = "服装原图"
    tripo = g.add(
        "tripo",
        430,
        0,
        operation="image-to-model",
        options={"image-to-model": dict(GARMENT_DETAIL_OPTIONS)},
    )
    tripo.name = "Tripo · 整件服装与细节贴图"
    export = g.add("garment_tripo_export", 860, 0)
    preview = g.add("mesh_preview", 860, 360)
    g.connect("begin", "exec", tripo.id, "exec")
    g.connect(image.id, "images", tripo.id, "images")
    g.connect(tripo.id, "exec", export.id, "exec")
    g.connect(tripo.id, "model", export.id, "model")
    clear = g.add("garment_clearance", 1290, 0)
    for port in ("exec", "model", "asset_files", "report"):
        g.connect(export.id, port, clear.id, port)
    g.connect(clear.id, "exec", "end", "exec")
    preview.x = 1290
    g.attach_view(clear.id, preview.id)
    g.nodes["end"].x = 1720
    return g

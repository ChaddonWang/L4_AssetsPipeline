"""Typed outputs for a general AI recognition/planning node."""
import json
from pathlib import Path
import re

from .ai_cap import _bounded, _facts

OUTPUT_TYPES = {"boolean": bool, "integer": int, "number": (int, float), "text": str,
                "array": list, "object": dict}
RESERVED_OUTPUTS = {"exec", "completed", "exec_true", "exec_false", "billing", "model"}
SKILL_NODES = frozenset({"prompt_ai", "ai_recognize", "ai_validate"})
WORKFLOW_RESOURCES = Path(__file__).resolve().parent / "resources"
MAX_MARKDOWN_BYTES = 256 * 1024


def cloth_skill_root():
    checkout = WORKFLOW_RESOURCES.parents[1] / ".agents" / "skills"
    return checkout if checkout.is_dir() else WORKFLOW_RESOURCES.parent / "workflow_skills"


def output_schema(fields):
    if not isinstance(fields, dict) or len(fields) > 32:
        raise ValueError("请用 JSON 对象定义至多 32 个 AI 输出")
    for name, datatype in fields.items():
        if (not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", name)
                or name in RESERVED_OUTPUTS or not isinstance(datatype, str) or datatype not in OUTPUT_TYPES):
            raise ValueError(f"无效的 AI 输出字段或类型: {name}")
    return fields


def workflow_skill_path(path):
    """Resolve a workflow document moved to a Skill, keeping external Markdown readable."""
    file = Path(path).expanduser()
    if not file.is_file() and ".agents" in file.parts:
        index = file.parts.index(".agents")
        if file.parts[index + 1:index + 2] == ("skills",):
            bundled = cloth_skill_root().joinpath(*file.parts[index + 2:])
            if bundled.is_file():
                return bundled
    if not file.is_file() and file.parts[-5:-2] == ("resources", "furniture", "skills") and file.name == "SKILL.md":
        installed = WORKFLOW_RESOURCES / "furniture/skills" / file.parent.name / "SKILL.md"
        if installed.is_file():
            return installed
    if file.suffix.lower() != ".md" or file.is_file() or file.name == "SKILL.md":
        return file
    folder = file.parent
    if folder.name in ("cloth", "normalization") and folder.parent.name == "resources":
        name = file.stem.replace("_", "-")
        skill = WORKFLOW_RESOURCES / folder.name / "skills" / name / "SKILL.md"
        return skill if skill.is_file() else file
    if folder.name == "checks":
        project, document = folder.parent, f"checks-{file.stem}"
    else:
        project, document = folder, file.stem
    if project.parent.name == "projects":
        name = f"{project.name}-{document}".replace("_", "-")
        skill = project.parent.parent / ".agents" / "skills" / name / "SKILL.md"
        if skill.is_file():
            return skill
    return file


def markdown(path):
    file = workflow_skill_path(path)
    if file.suffix.lower() != ".md" or not file.is_file() or file.stat().st_size > MAX_MARKDOWN_BYTES:
        raise ValueError("请选择不大于 256 KiB 的 Markdown 文件")
    contents = file.read_text(encoding="utf-8")
    if not contents.strip():
        raise ValueError("Markdown 文件为空")
    return contents


def skill_context(files):
    if not isinstance(files, list) or any(not isinstance(file, str) or not file.strip() for file in files):
        raise ValueError("AgentSkill 需要 Markdown 文件路径列表")
    sections = [f"## AgentSkill · {Path(file).parent.name}/{Path(file).name}\n\n{markdown(file)}"
                for file in dict.fromkeys(files)]
    return "\n\n".join(sections)


def document_context(inputs):
    return "\n\n".join(filter(None, (inputs.get("document", ""), inputs.get("agent_skill_text", ""))))


def project_skills(root):
    local = (root / ".agents" / "skills").glob("*/SKILL.md")
    built_in = WORKFLOW_RESOURCES.glob("*/skills/*/SKILL.md")
    installed = cloth_skill_root().glob("*/SKILL.md")
    return sorted({*local, *built_in, *installed})


def skill_display_name(path):
    file = Path(path)
    if file.name != "SKILL.md":
        return file.name
    try:
        title = re.search(r"^# [ \t]*(\S[^\r\n]*)", markdown(file), re.MULTILINE)
    except (OSError, ValueError):
        title = None
    return title.group(1).strip() if title else file.parent.name or file.name


def parse_outputs(value, fields):
    if not isinstance(value, dict) or value.keys() != fields.keys():
        raise ValueError(f"AI 返回字段与节点定义不匹配：需要 {list(fields)}，收到 {list(value)[:20] if isinstance(value, dict) else type(value).__name__}")
    for key, datatype in fields.items():
        expected = OUTPUT_TYPES[datatype]
        if not isinstance(expected, tuple):
            expected = (expected,)
        if type(value[key]) not in expected:
            raise ValueError(f"AI 输出 {key} 需要 {datatype}")
    # Validate nested payloads as well as scalar outputs.
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("AI 输出包含无法序列化的值") from exc
    return value


def recognize(params, inputs, providers, demo):
    fields = output_schema(params["outputs"])
    if not fields:
        raise ValueError("请至少定义一个 AI 输出")
    if demo:
        if params["offline_outputs"] is None:
            raise ValueError("AI 识别需要 API 实时模式，或配置显式离线样例")
        result = parse_outputs(params["offline_outputs"], fields)
    else:
        evidence = {}
        if "model" in inputs:
            evidence["mesh_facts"] = _facts(inputs["model"])
        if "report" in inputs:
            report = inputs["report"]
            evidence["report"] = _bounded(report)
            if isinstance(report, dict):
                if isinstance(notes := report.get("structure_notes"), str):
                    evidence["report"]["structure_notes"] = notes[:4000]
                for key in ("largest_components", "seam_candidates", "seam_tolerance", "coordinates", "component_count",
                            "panel_candidates", "opening_candidates", "outside_rays", "visible_panel_grid", "view_axes", "site_candidates"):
                    if key in report:
                        evidence["report"][key] = report[key]
        request = {"markdown": document_context(inputs), "prompt": inputs.get("text", ""), "evidence": evidence}
        if "previous_validation" in inputs:
            request["previous_validation"] = inputs["previous_validation"]
        if "planning_feedback" in inputs:
            request["planning_feedback"] = inputs["planning_feedback"]
        instruction = (params["instruction"] +
                       "\nReturn one JSON object, without Markdown, with exactly these fields and types: "
                       + json.dumps(fields, ensure_ascii=False) +
                       ". Use evidence when making decisions. Do not invent measurements or geometry IDs.")
        evidence_json = json.dumps(request, ensure_ascii=False)
        for attempt in range(2):
            reply = providers.prompt({**params, "instruction": instruction, "max_tokens": 8192, "json_output": True},
                                     evidence_json, inputs.get("images", [])).strip()
            fenced = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", reply, re.IGNORECASE | re.DOTALL)
            try:
                value = json.loads(fenced.group(1) if fenced else reply)
            except json.JSONDecodeError as exc:
                if attempt:
                    raise ValueError("AI 识别两次未返回有效 JSON 对象") from exc
                error = str(exc)
            else:
                if attempt or not isinstance(value, dict) or value.keys() == fields.keys():
                    result = parse_outputs(value, fields)
                    break
                error = f"Expected top-level keys {list(fields)}, received {list(value)[:20]}."
            providers.log("AI 识别输出格式无效 · 重试一次")
            instruction += f" Correct the output format. {error} Return all declared fields in one JSON object."
    return {**result, **({"model": inputs["model"]} if "model" in inputs else {})}

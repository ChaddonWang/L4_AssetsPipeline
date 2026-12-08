"""USD accounting for one run and estimates from published direct API rates."""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import json
from os import walk
from pathlib import Path
from threading import Lock
from uuid import NAMESPACE_URL, uuid5

ZERO = Decimal("0")
MILLION = Decimal("1000000")


class BudgetExceeded(ValueError):
    pass


def usd(value):
    try:
        amount = Decimal(str(value))
    except InvalidOperation:
        return None
    return amount if amount.is_finite() and amount >= ZERO else None


@dataclass(frozen=True)
class ProjectBilling:
    spent: Decimal = ZERO
    runs: int = 0
    estimated: int = 0
    unknown: int = 0

    def with_run(self, summary):
        amount = usd(summary.get("spent_usd"))
        estimated, unknown = (summary.get(key, 0) for key in ("estimated_calls", "unknown_calls"))
        if amount is None or any(type(count) is not int or count < 0 for count in (estimated, unknown)):
            return self
        return ProjectBilling(self.spent + amount, self.runs + 1, self.estimated + estimated, self.unknown + unknown)


def billing_path_id(project_file):
    return uuid5(NAMESPACE_URL, Path(project_file).resolve().as_uri()).hex


def read_project_billing(roots, graph, project_file=None, *, exclude_run=None):
    """Include saved and interrupted runs, using the project ID across path changes."""
    project_file = str(Path(project_file).resolve()) if project_file else None
    project_id = graph.billing_id or (billing_path_id(project_file) if project_file else None)
    node_ids = {node.id for node in graph.nodes.values() if node.kind not in ("begin", "end")}
    total = ProjectBilling()
    seen = set()
    runs = {}
    for root in {Path(root).resolve() for root in roots}:
        # A copied output directory can contain names the current OS cannot open.
        for directory, _, files in walk(root):
            if "billing.json" not in files:
                continue
            try:
                path = (Path(directory) / "billing.json").resolve()
                if path in seen:
                    continue
                seen.add(path)
                summary = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(summary, dict):
                    continue
                if owner_id := summary.get("billing_id"):
                    if owner_id != project_id:
                        continue
                elif owner := summary.get("project_file"):
                    if owner != project_file and billing_path_id(owner) != project_id:
                        continue
                else:
                    snapshot = json.loads(path.with_name("pipeline.json").read_text(encoding="utf-8"))
                    if snapshot["name"] != graph.name or not node_ids.intersection(node["id"] for node in snapshot["nodes"]):
                        continue
                run_id = summary.get("run_id")
                if exclude_run and run_id == exclude_run:
                    continue
                if not isinstance(run_id, str) or not run_id:
                    run_id = path
                modified = path.stat().st_mtime_ns
                candidate = (summary.get("finished") is True, modified)
                if run_id not in runs or candidate > runs[run_id][0]:
                    runs[run_id] = (candidate, summary)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
    for (finished, _), summary in runs.values():
        pending, unknown = summary.get("pending_calls", 0), summary.get("unknown_calls", 0)
        if not finished and type(pending) is int and pending > 0 and type(unknown) is int and unknown >= 0:
            summary = {**summary, "unknown_calls": unknown + pending}
        total = total.with_run(summary)
    return total


# Uncached input, cached input, short cache write, and output per million tokens.
# Standard OpenAI and peak DeepSeek direct API prices, checked 2026-11-23.
TEXT_PRICES = {
    ("OpenAI", "gpt-4.1-mini"): (".40", ".10", ".40", "1.60"),
    ("OpenAI", "gpt-6.2-sol"): ("2", ".10", "2.50", "10"),
    ("OpenAI", "gpt-6.2-astra"): ("8", ".40", "10", "40"),
    ("DeepSeek", "deepseek-flash"): (".30", ".006", ".30", "1.20"),
    ("DeepSeek", "deepseek-v4-pro"): ("1.32", ".044", "1.32", "3.96"),
}
DIRECT_ENDPOINTS = {"OpenAI": "https://api.openai.com/v1", "DeepSeek": "https://api.deepseek.com/v1"}


def text_rates(provider, endpoint, model, input_tokens):
    rates = TEXT_PRICES.get((provider, model)) if DIRECT_ENDPOINTS.get(provider) == endpoint.rstrip("/") else None
    if rates is None:
        return None
    base, cached, write, output = map(Decimal, rates)
    if provider == "OpenAI" and input_tokens > 272_000:
        return base * 2, cached * 2, write * 2, output * Decimal("1.5")
    return base, cached, write, output


def text_reservation(provider, endpoint, model, prompt, images, max_output):
    if images and (provider, model) != ("OpenAI", "gpt-4.1-mini"):
        return None
    # UTF-8 byte count overestimates ordinary text tokens. Include framing and
    # JSON response mode overhead, and price the full output incl. reasoning.
    input_upper = len(prompt.encode("utf-8")) + 1024
    # 6,144 patches times the published 1.62 multiplier, rounded up.
    input_upper += len(images) * 9954
    return counted_text_reservation(provider, endpoint, model, input_upper, max_output)


def counted_text_reservation(provider, endpoint, model, input_upper, max_output):
    rates = text_rates(provider, endpoint, model, input_upper)
    if rates is None:
        return None
    return (input_upper * max(rates[:3]) + max_output * rates[3]) / MILLION


def text_estimate(provider, endpoint, model, response):
    usage = response.get("usage")
    if not isinstance(usage, dict):
        return None
    if provider == "OpenAI":
        input_tokens, output_tokens = usage.get("input_tokens"), usage.get("output_tokens")
        details = usage.get("input_tokens_details")
        details = details if isinstance(details, dict) else {}
        cached = details.get("cached_tokens", 0)
        write = details.get("cache_write_tokens", 0)
    else:
        input_tokens, output_tokens = usage.get("prompt_tokens"), usage.get("completion_tokens")
        cached, write = usage.get("prompt_cache_hit_tokens", 0), 0
    if any(type(value) is not int or value < 0 for value in (input_tokens, output_tokens, cached, write)):
        return None
    if cached + write > input_tokens:
        return None
    rates = text_rates(provider, endpoint, model, input_tokens)
    if rates is None:
        return None
    base, hit, cache_write, output = rates
    return ((input_tokens - cached - write) * base + cached * hit + write * cache_write + output_tokens * output) / MILLION


class RunBudget:
    def __init__(self, limit=None, changed=None):
        self.limit = None if limit is None else usd(limit)
        if limit is not None and self.limit is None:
            raise ValueError("单次预算需要非负美元金额")
        self.changed = changed or (lambda _: None)
        self.lock = Lock()
        self.spent = self.hold = ZERO
        self.pending = {}
        self.estimated = self.unknown = self.blocked = 0
        self.sequence = 0

    def _snapshot(self):
        return {"limit_usd": float(self.limit) if self.limit is not None else None,
                "spent_usd": float(self.spent),
                "reserved_usd": float(sum(self.pending.values(), ZERO)), "pending_calls": len(self.pending),
                "unconfirmed_usd": float(self.hold), "estimated_calls": self.estimated,
                "unknown_calls": self.unknown, "blocked_calls": self.blocked}

    def snapshot(self):
        with self.lock:
            return self._snapshot()

    def reserve(self, ceiling, label):
        with self.lock:
            if self.limit is not None:
                remaining = self.limit - self.spent - self.hold - sum(self.pending.values(), ZERO)
                if ceiling is None or ceiling > remaining:
                    self.blocked += 1
                    self.changed(self._snapshot())
                    detail = "无法估算请求上限" if ceiling is None else f"最多预留 ${ceiling:.4f}，当前可用 ${max(ZERO, remaining):.4f}"
                    raise BudgetExceeded(f"{label} 已被单次预算拦截：{detail}")
            self.sequence += 1
            token = self.sequence
            self.pending[token] = ceiling if self.limit is not None else ZERO
            self.changed(self._snapshot())
            return token

    def settle(self, token, amount, estimated=False):
        with self.lock:
            ceiling = self.pending.pop(token, ZERO)
            if amount is None:
                self.unknown += 1
                self.hold += ceiling
            else:
                self.spent += amount
                self.estimated += int(estimated)
            self.changed(self._snapshot())

# Only the fixed-size text route has a published output-token count here.
def image_reservation(endpoint, model, size, quality, count, prompt, images):
    if (model=="gpt-image-2" and endpoint.rstrip("/")==DIRECT_ENDPOINTS["OpenAI"]
            and size=="1024x1024" and quality=="medium" and not images and 1<=int(count)<=10):
        # Official fixed-size medium output lists $0.053; round the published price up.
        return int(count)*(Decimal(".054")+Decimal(5*(len(prompt.encode())+1024))/MILLION)
    if endpoint.rstrip("/") != DIRECT_ENDPOINTS["OpenAI"] or model != "gpt-image-1.5" or images:
        return None
    sizes = {"1024x1024": (272, 1056, 4160), "1024x1536": (408, 1584, 6240), "1536x1024": (400, 1568, 6208)}
    if size not in sizes or quality not in ("low", "medium", "high") or not 1 <= int(count) <= 10:
        return None
    output = sizes[size][("low", "medium", "high").index(quality)]
    return Decimal(int(count) * (5*(len(prompt.encode()) + 1024) + 32*output)) / MILLION


def image_estimate(endpoint, model, result):
    if endpoint.rstrip("/") != DIRECT_ENDPOINTS["OpenAI"] or model not in ("gpt-image-1.5","gpt-image-2"):
        return None
    usage = result.get("usage") or {}
    details = usage.get("input_tokens_details") or {}
    counts = [details.get("text_tokens"), details.get("image_tokens"), usage.get("output_tokens")]
    if any(type(n) is not int or n < 0 for n in counts) or sum(counts[:2]) != usage.get("input_tokens"):
        return None
    return Decimal(sum(n*r for n,r in zip(counts,(5,8,30 if model=="gpt-image-2" else 32)))) / MILLION

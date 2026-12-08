"""Reusable model settings, serialized separately from credentials."""
import json
from copy import deepcopy

TEXT_PROVIDERS = ("OpenAI", "Claude", "DeepSeek")

NODE_PROVIDERS = {
    "prompt_ai": TEXT_PROVIDERS,
    "text_to_image": TEXT_PROVIDERS,
    "ai_recognize": ("OpenAI", "Claude", "DeepSeek"),
    "ai_validate": ("OpenAI", "Claude", "DeepSeek"),
    "asset_normalize": ("OpenAI", "Claude", "DeepSeek"),
    "image_generate": ("OpenAI",),
    "model_generate": ("Tripo", "Meshy"),
    "ai_cap": ("OpenAI", "Claude", "DeepSeek"),
}
EFFORTS = ("", "none", "low", "medium", "high", "xhigh")
PROFILE_VERSION = 2
DEEPSEEK_REASONING_PROFILES = {
    "deepseek_medium": {"name": "DeepSeek · 中等", "task": "text",
                        "provider": "DeepSeek", "model": "deepseek-flash", "effort": "high"},
    "deepseek_high": {"name": "DeepSeek · 高性能（仅文本）", "task": "text",
                      "provider": "DeepSeek", "model": "deepseek-v4-pro", "effort": "high"},
}
DEFAULT_PROFILES = {
    "sol_medium": {"name": "GPT-6.2 Sol · medium", "task": "text",
                   "provider": "OpenAI", "model": "gpt-6.2-sol", "effort": "medium"},
    "sol_high": {"name": "GPT-6.2 Sol · high", "task": "text",
                 "provider": "OpenAI", "model": "gpt-6.2-sol", "effort": "high"},
    "deepseek_fast": {"name": "DeepSeek · 快速", "task": "text",
                      "provider": "DeepSeek", "model": "deepseek-flash", "effort": "none"},
    **DEEPSEEK_REASONING_PROFILES,
}
TASK_PROVIDERS = {"text": TEXT_PROVIDERS, "image": NODE_PROVIDERS["image_generate"],
                  "3d": NODE_PROVIDERS["model_generate"]}


def default_profiles():
    return deepcopy(DEFAULT_PROFILES)


def upgrade_profiles(profiles, settings):
    # Legacy settings store the complete list, including any user removals.
    if settings.value("api/profiles_version", 1, type=int) >= PROFILE_VERSION:
        return profiles
    upgraded = dict(profiles)
    for key, profile in DEEPSEEK_REASONING_PROFILES.items():
        if key not in upgraded:
            upgraded[key] = deepcopy(profile)
    return upgraded


def save_profiles(settings, profiles):
    settings.setValue("api/profiles", json.dumps(profiles, ensure_ascii=False))
    settings.setValue("api/profiles_version", PROFILE_VERSION)


def compatible_profiles(kind, profiles):
    task = {"image_generate": "image", "model_generate": "3d"}.get(kind, "text")
    return {key: profile for key, profile in profiles.items()
            if profile["task"] == task and profile["provider"] in NODE_PROVIDERS[kind]}


def resolve_profile(kind, parameters, config):
    profile_id = parameters.get("api_profile", "")
    if not profile_id:
        return parameters
    profile = compatible_profiles(kind, config.profiles).get(profile_id)
    if profile is None:
        raise ValueError(f"找不到与节点兼容的 API 模板: {profile_id}")
    return {**parameters, "provider": profile["provider"], "model": profile["model"],
            "effort": profile["effort"]}

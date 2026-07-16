"""Model Router configuration and slash-command helpers.

Router is a virtual provider that dispatches each turn to a cheap model by
default and escalates to a stronger reasoning model when a deterministic,
heuristic check on the turn says the task warrants it. Unlike Mixture of
Agents (see ``moa_config.py``), it never calls more than one model per turn —
there is no fan-out/aggregation, only a selection step — so escalation costs
nothing beyond picking a different target for the single real API call.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

DEFAULT_ROUTER_PRESET_NAME = "default"

DEFAULT_ROUTER_CHEAP_MODEL: dict[str, str] = {
    "provider": "openrouter",
    "model": "deepseek/deepseek-v3.2",
}

DEFAULT_ROUTER_REASONING_MODEL: dict[str, str] = {
    "provider": "openrouter",
    "model": "anthropic/claude-opus-4.8",
}

# Every rule is opt-in via its presence with a non-None/non-empty value.
# A rule with an empty/zero/None value never trips — that's how a user
# disables an individual signal without disabling the whole preset.
DEFAULT_ESCALATION_RULES: dict[str, Any] = {
    "message_length_threshold": 800,
    "code_block_present": True,
    "tool_keywords": ["refactor", "architecture", "debug", "design", "why does"],
    "heavy_skills": ["axolotl", "plan"],
    # Rough estimated token count (~4 chars/token) across the whole
    # conversation so far. An absolute threshold rather than a fraction of
    # any one model's context window — the router doesn't know the target
    # model's window size before it has picked one, and computing it live
    # would mean a network probe on the hot per-turn decision path.
    "context_tokens_threshold": 20000,
}


def _coerce_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
    return default


def _coerce_int_or_none(value: Any) -> int | None:
    """Coerce to a positive int, or None when unset/blank/invalid/non-positive.

    None means "rule disabled" — matches the pattern used by MoA's
    ``reference_max_tokens`` (see moa_config.py).
    """
    if value is None or value == "":
        return None
    try:
        n = int(value)
    except (TypeError, ValueError):
        try:
            n = int(float(value))
        except (TypeError, ValueError):
            return None
    return n if n > 0 else None


def _coerce_str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    out = []
    for item in value:
        text = str(item or "").strip()
        if text:
            out.append(text)
    return out


def _clean_slot(slot: Any) -> dict[str, str] | None:
    if not isinstance(slot, dict):
        return None
    provider = str(slot.get("provider") or "").strip()
    model = str(slot.get("model") or "").strip()
    if not provider or not model:
        return None
    # Router is a virtual provider whose presets pick between real models. A
    # cheap_model/reasoning_model slot that pointed back at "router" would
    # create a recursive router turn. Reject it here so it can never be
    # saved: an invalid slot is dropped, falling back to the preset's
    # defaults, mirroring MoA's own recursion guard (_clean_slot in
    # moa_config.py).
    if provider.lower() == "router":
        return None
    return {"provider": provider, "model": model}


def _normalize_escalation_rules(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raw = {}
    return {
        "message_length_threshold": _coerce_int_or_none(
            raw.get("message_length_threshold", DEFAULT_ESCALATION_RULES["message_length_threshold"])
        ),
        "code_block_present": _coerce_bool(
            raw.get("code_block_present", DEFAULT_ESCALATION_RULES["code_block_present"]), True
        ),
        "tool_keywords": _coerce_str_list(
            raw.get("tool_keywords", DEFAULT_ESCALATION_RULES["tool_keywords"])
        ),
        "heavy_skills": _coerce_str_list(
            raw.get("heavy_skills", DEFAULT_ESCALATION_RULES["heavy_skills"])
        ),
        "context_tokens_threshold": _coerce_int_or_none(
            raw.get("context_tokens_threshold", DEFAULT_ESCALATION_RULES["context_tokens_threshold"])
        ),
    }


def _default_preset() -> dict[str, Any]:
    return {
        "cheap_model": deepcopy(DEFAULT_ROUTER_CHEAP_MODEL),
        "reasoning_model": deepcopy(DEFAULT_ROUTER_REASONING_MODEL),
        "sticky": True,
        "escalation_rules": deepcopy(DEFAULT_ESCALATION_RULES),
        "enabled": True,
    }


def _normalize_preset(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raw = {}

    cheap = _clean_slot(raw.get("cheap_model")) or deepcopy(DEFAULT_ROUTER_CHEAP_MODEL)
    reasoning = _clean_slot(raw.get("reasoning_model")) or deepcopy(DEFAULT_ROUTER_REASONING_MODEL)

    return {
        "enabled": _coerce_bool(raw.get("enabled"), True),
        "cheap_model": cheap,
        "reasoning_model": reasoning,
        # Once escalated mid-task, stay on reasoning_model for the rest of
        # the session rather than re-evaluating (and potentially
        # downgrading) every turn. See agent/router_loop.py.
        "sticky": _coerce_bool(raw.get("sticky"), True),
        "escalation_rules": _normalize_escalation_rules(raw.get("escalation_rules")),
    }


def normalize_router_config(raw: Any) -> dict[str, Any]:
    """Return validated router config with named presets.

    Mirrors ``moa_config.normalize_moa_config``: backward compatible with a
    flat shape where ``router`` itself contains ``cheap_model`` /
    ``reasoning_model`` / ``escalation_rules`` / ``sticky`` directly (no
    ``presets`` key) by treating the whole dict as the ``default`` preset.
    """
    if not isinstance(raw, dict):
        raw = {}

    presets_raw = raw.get("presets")
    presets: dict[str, dict[str, Any]] = {}
    if isinstance(presets_raw, dict):
        for name, preset in presets_raw.items():
            clean_name = str(name or "").strip()
            if clean_name:
                presets[clean_name] = _normalize_preset(preset)

    # Legacy/flat config becomes the default preset.
    if not presets:
        presets[DEFAULT_ROUTER_PRESET_NAME] = _normalize_preset(raw)

    default_name = str(raw.get("default_preset") or "").strip()
    if not default_name or default_name not in presets:
        default_name = next(iter(presets), DEFAULT_ROUTER_PRESET_NAME)
    if default_name not in presets:
        presets[default_name] = _default_preset()

    active_name = str(raw.get("active_preset") or "").strip()
    if active_name not in presets:
        active_name = ""

    active = presets[default_name]
    return {
        "default_preset": default_name,
        "active_preset": active_name,
        "presets": presets,
        # Compatibility/flattened view for callers that want "the" preset
        # without naming one — mirrors normalize_moa_config's shape.
        "cheap_model": deepcopy(active["cheap_model"]),
        "reasoning_model": deepcopy(active["reasoning_model"]),
        "sticky": active["sticky"],
        "escalation_rules": deepcopy(active["escalation_rules"]),
        "enabled": active["enabled"],
    }


def list_router_presets(config: Any) -> list[str]:
    cfg = normalize_router_config(config)
    return list(cfg["presets"].keys())


def resolve_router_preset(config: Any, name: str | None = None) -> dict[str, Any]:
    cfg = normalize_router_config(config)
    preset_name = str(name or cfg.get("default_preset") or DEFAULT_ROUTER_PRESET_NAME).strip()
    preset = cfg["presets"].get(preset_name)
    if preset is None:
        raise KeyError(preset_name)
    return deepcopy(preset)


def exact_router_preset_name(config: Any, text: str) -> str | None:
    """Return the preset name iff ``text`` exactly matches an *enabled* preset.

    Used by the no-explicit-provider switch path (bare ``/model <preset>``)
    to recognize a router preset name. Mirrors
    ``moa_config.exact_moa_preset_name`` — a disabled preset must not have a
    plain model switch silently pivot the session onto the router virtual
    provider; explicit selection via ``--provider router`` or ``/router on``
    still reaches a disabled preset.
    """
    wanted = str(text or "").strip()
    if not wanted:
        return None
    cfg = normalize_router_config(config)
    preset = cfg["presets"].get(wanted)
    if preset is None or not preset.get("enabled", True):
        return None
    return wanted


def set_active_router_preset(config: Any, name: str | None) -> dict[str, Any]:
    cfg = normalize_router_config(config)
    clean = str(name or "").strip()
    if clean and clean not in cfg["presets"]:
        raise KeyError(clean)
    cfg["active_preset"] = clean
    return cfg


def router_usage() -> str:
    return (
        "Usage: /router on [preset] | /router off | /router status  "
        "(on switches your session to the router provider — cheap model by "
        "default, escalates to the reasoning model per-turn based on "
        "config.yaml's router.escalation_rules; off restores your prior model)"
    )

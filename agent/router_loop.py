"""Model Router — dispatches each turn to a cheap model by default, escalating
to a stronger reasoning model only when a deterministic heuristic on the turn
says it's warranted.

This is the inverse of Mixture of Agents (agent/moa_loop.py): MoA fans out to
several models every turn and merges their output. Router never calls more
than one model per turn — it picks a single target and delegates, so
escalating costs nothing beyond choosing a different model for the one real
API call. There is no aggregation logic here to reimplement; the facade below
exists purely for the selection step, then hands off to the same
call_llm/resolve_runtime_provider chokepoint every other model call uses.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from agent.auxiliary_client import call_llm

logger = logging.getLogger(__name__)

_CODE_FENCE_RE = re.compile(r"```")
_TRACEBACK_RE = re.compile(r"traceback \(most recent call last\)|stacktrace", re.IGNORECASE)


def _slot_label(slot: dict[str, str]) -> str:
    return f"{(slot.get('provider') or '').strip()}:{(slot.get('model') or '').strip()}"


def _slot_runtime(slot: dict[str, str]) -> dict[str, Any]:
    """Resolve a router slot (cheap_model/reasoning_model) to real call kwargs.

    Mirrors agent.moa_loop._slot_runtime: a router slot is just a model
    selection and must be called the same way any model is called elsewhere,
    so it's routed through resolve_runtime_provider (the canonical
    provider -> api_mode/base_url/api_key resolver the CLI, gateway, and MoA
    all use) rather than a bare provider/model that leaves auto-detection to
    guess. Falls back to the bare provider/model on any resolution error so a
    misconfigured slot still attempts the call.
    """
    provider = str(slot.get("provider") or "").strip()
    model = str(slot.get("model") or "").strip()
    out: dict[str, Any] = {"provider": provider, "model": model}
    try:
        from hermes_cli.runtime_provider import resolve_runtime_provider

        rt = resolve_runtime_provider(requested=provider, target_model=model)
        if rt.get("base_url"):
            out["base_url"] = rt["base_url"]
        if rt.get("api_key"):
            out["api_key"] = rt["api_key"]
        if rt.get("api_mode"):
            out["api_mode"] = rt["api_mode"]
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("Router slot runtime resolution failed for %s: %s", _slot_label(slot), exc)
    return out


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    """Return the plain text of the most recent user message, or ''."""
    for m in reversed(messages or []):
        if m.get("role") != "user":
            continue
        content = m.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [
                str(block.get("text") or "")
                for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            ]
            return "\n".join(parts)
        return ""
    return ""


def _skill_blobs_referenced(messages: list[dict[str, Any]]) -> list[str]:
    """Return the lowercased tool-call argument text of every skill-related
    tool call in the conversation so far.

    A shallow substring scan rather than a schema-aware parse: skill tools
    (skill_view, skill_manage, etc.) each take differently-named arguments,
    but a heavy skill's name reliably appears somewhere in the call's raw
    arguments text either way. This is enough to answer "was this skill
    referenced", without coupling the router to any one tool's parameter
    schema.
    """
    blobs: list[str] = []
    for m in messages or []:
        for tc in (m.get("tool_calls") or []):
            fn = (tc.get("function") or {}) if isinstance(tc, dict) else {}
            name = str(fn.get("name") or "")
            if "skill" not in name.lower():
                continue
            blobs.append(str(fn.get("arguments") or "").lower())
    return blobs


def _context_tokens_estimate(messages: list[dict[str, Any]]) -> int:
    """Rough estimated token count across the whole conversation so far.

    Reuses agent.model_metadata's rough estimator (the same ~4-chars/token
    pre-flight estimate context compression triggers on) rather than a new
    count. Deliberately NOT a fraction of any one model's context window:
    the router hasn't picked a target model yet at decision time, and
    resolving a model's real context length can involve a live network
    probe (see get_model_context_length) — far too slow for a per-turn
    heuristic that must stay cheap to evaluate.
    """
    try:
        from agent.model_metadata import estimate_messages_tokens_rough

        return estimate_messages_tokens_rough(messages)
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("Router context-tokens estimate failed: %s", exc)
        return 0


def decide_route(
    messages: list[dict[str, Any]],
    preset: dict[str, Any],
    *,
    already_escalated: bool = False,
) -> str:
    """Pure, deterministic turn-routing decision. Returns "cheap" or "reasoning".

    No LLM call: every signal is a cheap local check on the turn already in
    hand, so evaluating this never itself eats into the savings the router
    exists to create. Signals are OR'd — any configured rule tripping
    escalates the turn. A rule whose configured value is None/empty/zero
    never fires, which is how a user disables one signal without disabling
    routing altogether.
    """
    if preset.get("sticky", True) and already_escalated:
        return "reasoning"

    rules = preset.get("escalation_rules") or {}
    text = _last_user_text(messages)

    length_threshold = rules.get("message_length_threshold")
    if length_threshold and len(text) >= length_threshold:
        return "reasoning"

    if rules.get("code_block_present") and (_CODE_FENCE_RE.search(text) or _TRACEBACK_RE.search(text)):
        return "reasoning"

    keywords = rules.get("tool_keywords") or []
    if keywords:
        low = text.lower()
        if any(kw.lower() in low for kw in keywords if kw):
            return "reasoning"

    heavy_skills = rules.get("heavy_skills") or []
    if heavy_skills:
        blobs = _skill_blobs_referenced(messages)
        if blobs and any(hs.lower() in blob for hs in heavy_skills for blob in blobs):
            return "reasoning"

    tokens_threshold = rules.get("context_tokens_threshold")
    if tokens_threshold and _context_tokens_estimate(messages) >= tokens_threshold:
        return "reasoning"

    return "cheap"


class RouterChatCompletions:
    """OpenAI-chat-compatible facade that picks ONE real model per turn.

    Unlike MoAChatCompletions (agent.moa_loop), this never fans out to
    multiple models — it evaluates the configured heuristics once, resolves
    the winning slot through the same runtime chokepoint every real provider
    uses, and delegates the call as-is.
    """

    def __init__(self, preset_name: str):
        self.preset_name = preset_name or "default"
        # Sticky escalation state for the lifetime of this facade instance —
        # i.e. the session, since agent.client is not rebuilt between turns
        # under normal operation. Once True, decide_route always returns
        # "reasoning" without re-evaluating, so a multi-step task flagged
        # complex never quietly downgrades mid-task.
        self.escalated = False
        # Resolved slot ({provider, model}) and tier ("cheap"/"reasoning")
        # from the most recent create(), exposed for session cost/display
        # accounting the same way MoAClient exposes last_aggregator_slot.
        self.last_route_slot: dict[str, Any] | None = None
        self.last_route_tier: str | None = None

    def create(self, **api_kwargs: Any) -> Any:
        from hermes_cli.config import load_config
        from hermes_cli.router_config import resolve_router_preset

        preset = resolve_router_preset(load_config().get("router") or {}, self.preset_name)
        messages = list(api_kwargs.get("messages") or [])

        if not preset.get("enabled", True):
            tier, slot = "cheap", preset["cheap_model"]
        else:
            tier = decide_route(messages, preset, already_escalated=self.escalated)
            slot = preset["reasoning_model"] if tier == "reasoning" else preset["cheap_model"]
            if tier == "reasoning" and preset.get("sticky", True):
                self.escalated = True

        if slot.get("provider") == "router":
            raise RuntimeError("Router slot cannot point at another router preset")

        self.last_route_slot = dict(slot)
        self.last_route_tier = tier

        stream = bool(api_kwargs.get("stream"))
        stream_kwargs: dict[str, Any] = {}
        if stream:
            stream_kwargs["stream"] = True
            stream_kwargs["stream_options"] = api_kwargs.get("stream_options") or {"include_usage": True}
            if api_kwargs.get("timeout") is not None:
                stream_kwargs["timeout"] = api_kwargs["timeout"]

        return call_llm(
            task="router_turn",
            messages=messages,
            temperature=api_kwargs.get("temperature"),
            max_tokens=api_kwargs.get("max_tokens"),
            tools=api_kwargs.get("tools"),
            extra_body=api_kwargs.get("extra_body"),
            **stream_kwargs,
            **_slot_runtime(slot),
        )


class RouterClient:
    def __init__(self, preset_name: str):
        self.chat = type("_RouterChat", (), {})()
        self.chat.completions = RouterChatCompletions(preset_name)

    @property
    def last_route_slot(self) -> Any:
        """Resolved slot ({provider, model}) from the most recent create(),
        or None. Read by session cost accounting to price the turn at its
        real model instead of the virtual preset name."""
        return getattr(self.chat.completions, "last_route_slot", None)

    @property
    def last_route_tier(self) -> Any:
        return getattr(self.chat.completions, "last_route_tier", None)

    @property
    def escalated(self) -> bool:
        return bool(getattr(self.chat.completions, "escalated", False))

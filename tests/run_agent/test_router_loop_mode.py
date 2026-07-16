from types import SimpleNamespace

from run_agent import AIAgent


def _response(content="done", *, tool_calls=None):
    message = SimpleNamespace(content=content, tool_calls=tool_calls or [])
    choice = SimpleNamespace(message=message, finish_reason="stop")
    return SimpleNamespace(choices=[choice], usage=None, model="fake-model")


# ---------------------------------------------------------------------------
# decide_route — pure heuristic unit tests
# ---------------------------------------------------------------------------

from hermes_cli.router_config import resolve_router_preset  # noqa: E402
from agent.router_loop import decide_route  # noqa: E402


def _preset(**overrides):
    cfg = resolve_router_preset({}, "default")
    cfg.update(overrides)
    return cfg


def _messages(text):
    return [{"role": "user", "content": text}]


def test_decide_route_short_message_stays_cheap():
    assert decide_route(_messages("hi there"), _preset()) == "cheap"


def test_decide_route_long_message_escalates():
    preset = _preset()
    long_text = "x" * (preset["escalation_rules"]["message_length_threshold"] + 1)
    assert decide_route(_messages(long_text), preset) == "reasoning"


def test_decide_route_code_fence_escalates():
    assert decide_route(_messages("here is some code:\n```python\nx=1\n```"), _preset()) == "reasoning"


def test_decide_route_traceback_escalates():
    assert decide_route(_messages("Traceback (most recent call last):\n  File x"), _preset()) == "reasoning"


def test_decide_route_tool_keyword_escalates():
    assert decide_route(_messages("please refactor this module"), _preset()) == "reasoning"
    assert decide_route(_messages("REFACTOR this please"), _preset()) == "reasoning"


def test_decide_route_heavy_skill_reference_escalates():
    messages = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"function": {"name": "skill_view", "arguments": '{"name": "axolotl"}'}}
            ],
        },
        {"role": "tool", "content": "skill loaded"},
        {"role": "user", "content": "keep going"},
    ]
    assert decide_route(messages, _preset()) == "reasoning"


def test_decide_route_context_tokens_threshold_escalates():
    preset = _preset()
    preset["escalation_rules"] = dict(preset["escalation_rules"])
    preset["escalation_rules"]["context_tokens_threshold"] = 10
    messages = [{"role": "user", "content": "x" * 200}]
    assert decide_route(messages, preset) == "reasoning"


def test_decide_route_disabled_rule_never_fires():
    preset = _preset()
    preset["escalation_rules"] = dict(preset["escalation_rules"])
    preset["escalation_rules"]["message_length_threshold"] = 0
    long_text = "x" * 5000
    assert decide_route(_messages(long_text), preset) == "cheap"


def test_decide_route_sticky_already_escalated_stays_reasoning():
    preset = _preset(sticky=True)
    assert decide_route(_messages("hi"), preset, already_escalated=True) == "reasoning"


def test_decide_route_non_sticky_ignores_already_escalated_flag():
    """already_escalated is only honored when sticky is True — a non-sticky
    preset re-evaluates every turn regardless of caller-passed state."""
    preset = _preset(sticky=False)
    assert decide_route(_messages("hi"), preset, already_escalated=True) == "cheap"


# ---------------------------------------------------------------------------
# Virtual runtime resolution
# ---------------------------------------------------------------------------

def test_router_runtime_provider_uses_virtual_endpoint():
    from hermes_cli.runtime_provider import resolve_runtime_provider

    runtime = resolve_runtime_provider(requested="router", target_model="default")

    assert runtime["provider"] == "router"
    assert runtime["base_url"] == "router://local"
    assert runtime["api_key"] == "router-virtual-provider"


# ---------------------------------------------------------------------------
# RouterClient facade — dispatch + sticky state
# ---------------------------------------------------------------------------

def test_router_virtual_provider_dispatches_cheap_model(monkeypatch, tmp_path):
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text(
        """
router:
  default_preset: default
  presets:
    default:
      cheap_model:
        provider: openrouter
        model: deepseek/deepseek-v3.2
      reasoning_model:
        provider: openrouter
        model: anthropic/claude-opus-4.8
      sticky: true
""".strip(),
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    calls = []

    def fake_call_llm(**kwargs):
        calls.append(kwargs)
        return _response("cheap acted")

    monkeypatch.setattr("agent.router_loop.call_llm", fake_call_llm)

    agent = AIAgent(
        api_key="router-virtual-provider",
        base_url="http://127.0.0.1/v1",
        model="default",
        provider="router",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
        enabled_toolsets=["file"],
        max_iterations=1,
    )
    monkeypatch.setattr(
        agent,
        "_create_request_openai_client",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("Router calls must use RouterClient, not a request OpenAI client")
        ),
    )

    result = agent.run_conversation("hi")

    assert result["final_response"] == "cheap acted"
    assert agent.base_url == "router://local"
    assert len(calls) == 1
    assert calls[0]["task"] == "router_turn"
    assert calls[0]["provider"] == "openrouter"
    assert calls[0]["model"] == "deepseek/deepseek-v3.2"


def test_router_escalates_on_keyword_and_stays_sticky(monkeypatch, tmp_path):
    """Once a turn escalates with sticky=true, a later, otherwise-cheap turn
    must still route to reasoning_model rather than downgrading mid-task."""
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text(
        """
router:
  default_preset: default
  presets:
    default:
      cheap_model:
        provider: openrouter
        model: deepseek/deepseek-v3.2
      reasoning_model:
        provider: openrouter
        model: anthropic/claude-opus-4.8
      sticky: true
""".strip(),
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))

    from agent.router_loop import RouterChatCompletions

    facade = RouterChatCompletions("default")
    calls = []

    def fake_call_llm(**kwargs):
        calls.append(kwargs)
        return _response("acted")

    monkeypatch.setattr("agent.router_loop.call_llm", fake_call_llm)

    # Turn 1: triggers escalation via a tool keyword.
    facade.create(messages=[{"role": "user", "content": "please refactor this whole module"}])
    assert facade.last_route_tier == "reasoning"
    assert facade.escalated is True

    # Turn 2: on its own this message would route "cheap", but sticky state
    # must keep it on reasoning_model.
    facade.create(messages=[{"role": "user", "content": "ok thanks"}])
    assert facade.last_route_tier == "reasoning"
    assert calls[1]["model"] == "anthropic/claude-opus-4.8"


def test_router_non_sticky_downgrades_after_escalation(monkeypatch, tmp_path):
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text(
        """
router:
  default_preset: default
  presets:
    default:
      cheap_model:
        provider: openrouter
        model: deepseek/deepseek-v3.2
      reasoning_model:
        provider: openrouter
        model: anthropic/claude-opus-4.8
      sticky: false
""".strip(),
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))

    from agent.router_loop import RouterChatCompletions

    facade = RouterChatCompletions("default")

    def fake_call_llm(**kwargs):
        return _response("acted")

    monkeypatch.setattr("agent.router_loop.call_llm", fake_call_llm)

    facade.create(messages=[{"role": "user", "content": "please refactor this whole module"}])
    assert facade.last_route_tier == "reasoning"

    facade.create(messages=[{"role": "user", "content": "ok thanks"}])
    assert facade.last_route_tier == "cheap"


def test_router_disabled_preset_always_uses_cheap_model(monkeypatch, tmp_path):
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text(
        """
router:
  default_preset: default
  presets:
    default:
      cheap_model:
        provider: openrouter
        model: deepseek/deepseek-v3.2
      reasoning_model:
        provider: openrouter
        model: anthropic/claude-opus-4.8
      enabled: false
""".strip(),
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))

    from agent.router_loop import RouterChatCompletions

    facade = RouterChatCompletions("default")

    def fake_call_llm(**kwargs):
        return _response("acted")

    monkeypatch.setattr("agent.router_loop.call_llm", fake_call_llm)

    facade.create(messages=[{"role": "user", "content": "please refactor this whole module and debug it"}])
    assert facade.last_route_tier == "cheap"

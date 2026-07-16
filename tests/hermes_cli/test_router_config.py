from hermes_cli.router_config import (
    DEFAULT_ROUTER_CHEAP_MODEL,
    DEFAULT_ROUTER_PRESET_NAME,
    DEFAULT_ROUTER_REASONING_MODEL,
    exact_router_preset_name,
    normalize_router_config,
    resolve_router_preset,
    set_active_router_preset,
)


def test_normalize_router_config_uses_default_named_preset():
    cfg = normalize_router_config({})

    assert cfg["default_preset"] == DEFAULT_ROUTER_PRESET_NAME
    assert list(cfg["presets"]) == [DEFAULT_ROUTER_PRESET_NAME]
    assert cfg["cheap_model"] == DEFAULT_ROUTER_CHEAP_MODEL
    assert cfg["reasoning_model"] == DEFAULT_ROUTER_REASONING_MODEL
    assert cfg["sticky"] is True


def test_normalize_router_config_preserves_named_presets():
    cfg = normalize_router_config(
        {
            "default_preset": "coding",
            "presets": {
                "coding": {
                    "cheap_model": {"provider": "openrouter", "model": "deepseek/deepseek-v3.2"},
                    "reasoning_model": {"provider": "openrouter", "model": "anthropic/claude-opus-4.8"},
                },
                "review": {
                    "cheap_model": {"provider": "openai-codex", "model": "gpt-5.5"},
                    "reasoning_model": {"provider": "openrouter", "model": "anthropic/claude-opus-4.8"},
                },
            },
        }
    )

    assert cfg["default_preset"] == "coding"
    assert set(cfg["presets"]) == {"coding", "review"}
    assert cfg["cheap_model"] == {"provider": "openrouter", "model": "deepseek/deepseek-v3.2"}


def test_legacy_flat_config_becomes_default_preset():
    cfg = normalize_router_config(
        {
            "cheap_model": {"provider": "openai-codex", "model": "gpt-5.5"},
            "reasoning_model": {"provider": "openrouter", "model": "anthropic/claude-opus-4.8"},
        }
    )

    assert cfg["presets"][DEFAULT_ROUTER_PRESET_NAME]["cheap_model"] == {
        "provider": "openai-codex", "model": "gpt-5.5"
    }


def test_normalize_router_config_tolerates_bad_escalation_rule_values():
    """Hand-edited config.yaml values that don't coerce must degrade to
    defaults/disabled instead of crashing."""
    cfg = normalize_router_config(
        {
            "presets": {
                "broken": {
                    "escalation_rules": {
                        "message_length_threshold": "notanumber",
                        "context_tokens_threshold": "",
                        "tool_keywords": "not-a-list",
                        "heavy_skills": 5,
                        "code_block_present": "maybe",
                    }
                }
            }
        }
    )

    rules = cfg["presets"]["broken"]["escalation_rules"]
    assert rules["message_length_threshold"] is None
    assert rules["context_tokens_threshold"] is None
    assert rules["tool_keywords"] == []
    assert rules["heavy_skills"] == []
    # Unparseable bool string degrades to the field's own default (True).
    assert rules["code_block_present"] is True


def test_normalize_router_config_coerces_numeric_strings():
    cfg = normalize_router_config(
        {"escalation_rules": {"message_length_threshold": "800", "context_tokens_threshold": "20000.0"}}
    )

    rules = cfg["presets"][DEFAULT_ROUTER_PRESET_NAME]["escalation_rules"]
    assert rules["message_length_threshold"] == 800
    assert rules["context_tokens_threshold"] == 20000


def test_normalize_router_config_sticky_coercion():
    cfg_true = normalize_router_config({"sticky": "true"})
    cfg_false = normalize_router_config({"sticky": "false"})
    cfg_default = normalize_router_config({"sticky": "not-a-bool"})

    assert cfg_true["sticky"] is True
    assert cfg_false["sticky"] is False
    assert cfg_default["sticky"] is True


def test_exact_preset_matching_is_not_fuzzy():
    config = {"presets": {"coding": {}, "review": {}}}

    assert exact_router_preset_name(config, "coding") == "coding"
    assert exact_router_preset_name(config, "cod") is None
    assert exact_router_preset_name(config, "coding please fix this") is None


def test_exact_preset_matching_skips_disabled_presets():
    """A disabled preset must not match the implicit bare-name switch path,
    mirroring MoA's #55187 fix."""
    config = {
        "presets": {
            "default": {"enabled": False},
            "klo": {"enabled": False},
        },
    }
    assert exact_router_preset_name(config, "default") is None
    assert exact_router_preset_name(config, "klo") is None


def test_exact_preset_matching_allows_enabled_presets():
    config = {
        "presets": {
            "fast": {"enabled": True},
            "slow": {"enabled": False},
        },
    }
    assert exact_router_preset_name(config, "fast") == "fast"
    assert exact_router_preset_name(config, "slow") is None
    assert exact_router_preset_name({"presets": {"x": {}}}, "x") == "x"


def test_active_preset_toggle_validation():
    config = {"default_preset": "coding", "presets": {"coding": {}, "review": {}}}

    active = set_active_router_preset(config, "review")
    assert active["active_preset"] == "review"

    inactive = set_active_router_preset(active, "")
    assert inactive["active_preset"] == ""


def test_resolve_router_preset_returns_requested_model_set():
    cfg = normalize_router_config(
        {
            "presets": {
                "coding": {"cheap_model": {"provider": "openai-codex", "model": "gpt-5.5"}},
                "review": {"cheap_model": {"provider": "openrouter", "model": "deepseek/deepseek-v3.2"}},
            }
        }
    )

    assert resolve_router_preset(cfg, "review")["cheap_model"] == {
        "provider": "openrouter", "model": "deepseek/deepseek-v3.2"
    }


def test_router_provider_rejected_as_cheap_slot():
    """A cheap_model slot pointing at the router virtual provider is dropped,
    so a preset cannot recursively reference another router turn."""
    cfg = normalize_router_config(
        {"presets": {"p": {"cheap_model": {"provider": "router", "model": "default"}}}}
    )

    assert cfg["presets"]["p"]["cheap_model"] != {"provider": "router", "model": "default"}
    assert cfg["presets"]["p"]["cheap_model"] == DEFAULT_ROUTER_CHEAP_MODEL


def test_router_provider_rejected_as_reasoning_slot():
    """A reasoning_model slot pointing at the router virtual provider is
    dropped and falls back to the default reasoning model."""
    cfg = normalize_router_config(
        {"presets": {"p": {"reasoning_model": {"provider": "router", "model": "default"}}}}
    )

    reasoning = cfg["presets"]["p"]["reasoning_model"]
    assert reasoning["provider"] != "router"
    assert reasoning == DEFAULT_ROUTER_REASONING_MODEL


def test_router_provider_rejected_case_insensitive():
    """Case variants like ``Router`` are also blocked."""
    cfg = normalize_router_config(
        {"presets": {"p": {"reasoning_model": {"provider": "Router", "model": "default"}}}}
    )

    assert cfg["presets"]["p"]["reasoning_model"]["provider"] != "router"
    assert cfg["presets"]["p"]["reasoning_model"] == DEFAULT_ROUTER_REASONING_MODEL


def test_escalation_rules_default_values():
    cfg = normalize_router_config({})
    rules = cfg["presets"][DEFAULT_ROUTER_PRESET_NAME]["escalation_rules"]

    assert rules["message_length_threshold"] == 800
    assert rules["code_block_present"] is True
    assert "refactor" in rules["tool_keywords"]
    assert "axolotl" in rules["heavy_skills"]
    assert rules["context_tokens_threshold"] == 20000


def test_escalation_rules_can_be_individually_disabled():
    """Setting a rule to null/0/empty disables just that signal without
    disabling routing altogether."""
    cfg = normalize_router_config(
        {
            "escalation_rules": {
                "message_length_threshold": 0,
                "code_block_present": False,
                "tool_keywords": [],
                "heavy_skills": [],
                "context_tokens_threshold": None,
            }
        }
    )
    rules = cfg["presets"][DEFAULT_ROUTER_PRESET_NAME]["escalation_rules"]

    assert rules["message_length_threshold"] is None
    assert rules["code_block_present"] is False
    assert rules["tool_keywords"] == []
    assert rules["heavy_skills"] == []
    assert rules["context_tokens_threshold"] is None

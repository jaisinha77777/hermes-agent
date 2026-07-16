import queue
from unittest.mock import patch

from cli import HermesCLI


def _make_cli():
    cli = HermesCLI.__new__(HermesCLI)
    cli.config = {
        "router": {
            "default_preset": "default",
            "presets": {
                "default": {
                    "cheap_model": {"provider": "openrouter", "model": "deepseek/deepseek-v3.2"},
                    "reasoning_model": {"provider": "openrouter", "model": "anthropic/claude-opus-4.8"},
                    "sticky": True,
                },
                "review": {
                    "cheap_model": {"provider": "openai-codex", "model": "gpt-5.5"},
                    "reasoning_model": {"provider": "openrouter", "model": "anthropic/claude-opus-4.8"},
                    "sticky": True,
                },
                "disabled-preset": {
                    "cheap_model": {"provider": "openrouter", "model": "deepseek/deepseek-v3.2"},
                    "reasoning_model": {"provider": "openrouter", "model": "anthropic/claude-opus-4.8"},
                    "enabled": False,
                },
            },
        }
    }
    cli._pending_input = queue.Queue()
    cli._pending_agent_seed = None
    cli._agent_running = False
    cli.agent = None
    cli.provider = "openrouter"
    cli.requested_provider = "openrouter"
    cli.model = "anthropic/claude-opus-4.8"
    cli.api_key = "test-key"
    cli.base_url = "https://openrouter.ai/api/v1"
    cli.api_mode = "chat_completions"
    return cli


def test_router_bare_shows_usage_no_switch():
    cli = _make_cli()
    with patch("cli._cprint"):
        assert cli.process_command("/router") is True
    assert cli.provider != "router"


def test_router_on_switches_to_default_preset_and_records_restore():
    cli = _make_cli()
    with patch("cli._cprint"):
        cli.process_command("/router on")
    assert cli.provider == "router"
    assert cli.requested_provider == "router"
    assert cli.model == "default"
    assert cli.base_url == "router://local"
    assert cli.agent is None
    assert cli._router_restore_model["provider"] == "openrouter"
    assert cli._router_restore_model["model"] == "anthropic/claude-opus-4.8"


def test_router_on_with_named_preset():
    cli = _make_cli()
    with patch("cli._cprint"):
        cli.process_command("/router on review")
    assert cli.provider == "router"
    assert cli.model == "review"


def test_router_on_unknown_preset_does_not_switch():
    cli = _make_cli()
    with patch("cli._cprint") as mock_print:
        cli.process_command("/router on bogus")
    assert cli.provider == "openrouter"
    assert any("not found" in str(c.args) for c in mock_print.call_args_list)


def test_router_on_disabled_preset_rejected_by_name():
    cli = _make_cli()
    with patch("cli._cprint"):
        cli.process_command("/router on disabled-preset")
    # Explicit /router on <name> still checks enabled via exact_router_preset_name.
    assert cli.provider == "openrouter"


def test_router_off_when_not_active():
    cli = _make_cli()
    with patch("cli._cprint") as mock_print:
        cli.process_command("/router off")
    assert cli.provider == "openrouter"
    assert any("not active" in str(c.args) for c in mock_print.call_args_list)


def test_router_on_then_off_restores_previous_model():
    cli = _make_cli()
    with patch("cli._cprint"):
        cli.process_command("/router on")
        assert cli.provider == "router"
        cli.process_command("/router off")
    assert cli.provider == "openrouter"
    assert cli.model == "anthropic/claude-opus-4.8"
    assert cli.base_url == "https://openrouter.ai/api/v1"
    assert cli._router_restore_model is None


def test_router_off_without_restore_snapshot_leaves_provider_unchanged():
    """Simulates the router having been selected via /model rather than
    /router on — there is nothing recorded to restore, so off must not
    silently null out the session's provider/model."""
    cli = _make_cli()
    cli.provider = "router"
    cli.requested_provider = "router"
    cli.model = "default"
    with patch("cli._cprint") as mock_print:
        cli.process_command("/router off")
    assert cli.provider == "router"
    assert any("/model" in str(c.args) for c in mock_print.call_args_list)


def test_router_status_when_off_reports_default_preset():
    cli = _make_cli()
    with patch("cli._cprint") as mock_print:
        cli.process_command("/router status")
    printed = " ".join(str(c.args) for c in mock_print.call_args_list)
    assert "off" in printed.lower()
    assert "default" in printed


def test_router_status_when_on_reports_escalation_state():
    cli = _make_cli()
    with patch("cli._cprint"):
        cli.process_command("/router on")
    with patch("cli._cprint") as mock_print:
        cli.process_command("/router status")
    printed = " ".join(str(c.args) for c in mock_print.call_args_list)
    assert "ON" in printed
    assert "Escalated this session" in printed

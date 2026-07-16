---
sidebar_position: 7
title: "Model Routing"
description: "Create named router presets that dispatch each turn to a cheap model by default, escalating to a reasoning model only when a turn needs it"
---

# Model Routing

Model Router is a virtual model provider. Each named router preset appears as a selectable model under the `router` provider.

It is the inverse of [Mixture of Agents](./mixture-of-agents.md): instead of fanning out to multiple models every turn, a router preset calls exactly one model per turn — a **cheap model by default**, escalating to a **stronger reasoning model** only when a deterministic, heuristic check on the turn says it's warranted. There is no extra classifier call: the heuristics are cheap local checks (message length, code fences, keywords, a loaded skill, accumulated context size), so evaluating them never itself eats into the token savings the router exists to create.

Use Router when most of your turns are simple (quick questions, small edits, routine tool calls) but some turns are genuinely hard (refactors, debugging, architecture decisions) and you want to pay reasoning-model prices only for those.

## Select the router as your model

You can select a preset through the normal model picker surfaces:

```bash
/model default --provider router
/model review --provider router
```

Router presets are selectable wherever MoA presets are, because Router is a normal provider in the model system:

- **CLI `/model`** — `/model <preset> --provider router`, or `/model --provider router` for the default preset. A bare `/model <preset>` also works when the name exactly matches an *enabled* configured preset.
- **`hermes model`** — a `Model Router` provider row appears with your preset names as its models, including the interactive terminal picker.

## Slash command

`/router on|off|status` toggles the router for the rest of the session (CLI only for now — this is a persistent switch, unlike `/moa`'s one-shot sugar):

```bash
/router on              # switch to the default preset
/router on review       # switch to a named preset
/router status          # show the active preset, cheap/reasoning slots, and escalation state
/router off             # restore whatever model you were on before /router on
```

`/router on` remembers your current provider/model so `/router off` can restore it exactly. If Router was selected via the model picker instead of `/router on`, there's nothing recorded to restore — use `/model` to switch away.

## How it works in the agent loop

For each main model call when provider `router` is selected, Hermes:

1. resolves the selected preset by name;
2. evaluates the preset's `escalation_rules` against the latest user turn — message length, a code fence or traceback shape, tool keywords, a referenced "heavy" skill, and the conversation's estimated token count;
3. if any rule trips (or the preset is `sticky` and a prior turn this session already escalated), picks `reasoning_model`; otherwise picks `cheap_model`;
4. calls the resolved model through the same runtime resolution every real provider uses — no fan-out, no aggregation, just a single real API call;
5. treats that response as the real model response, tool calls and all;
6. on the next model iteration, the same decision runs again over the updated conversation (unless sticky escalation already locked it to `reasoning_model`).

Because Router is selected through the normal model system, it composes automatically with `/goal`, TUI sessions, and Desktop chat, the same way MoA does.

## Configure presets

Add named router presets under `router:` in config.yaml:

```yaml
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
      # Once a turn escalates, stay on reasoning_model for the rest of the
      # session instead of re-evaluating (and potentially downgrading) every
      # turn.
      sticky: true
      escalation_rules:
        message_length_threshold: 800
        code_block_present: true
        tool_keywords: ["refactor", "architecture", "debug", "design", "why does"]
        heavy_skills: ["axolotl", "plan"]
        context_tokens_threshold: 20000
      enabled: true
```

Default preset:

- cheap: `openrouter:deepseek/deepseek-v3.2`
- reasoning: `openrouter:anthropic/claude-opus-4.8`
- sticky: `true`

### Tuning escalation heuristics

Every rule is independent and OR'd together — any one tripping escalates the turn:

| Rule | Trips when... |
|---|---|
| `message_length_threshold` | the latest user message is at least this many characters |
| `code_block_present` | the latest user message contains a ` ``` ` fence or a traceback/stack-trace shape |
| `tool_keywords` | the latest user message contains any of these keywords (case-insensitive substring match) |
| `heavy_skills` | a tool call referencing one of these skill names has occurred in the conversation |
| `context_tokens_threshold` | the conversation's rough estimated token count (~4 chars/token) reaches this many tokens |

Set a rule to `null`/`0`/an empty list to disable just that signal without disabling routing altogether. Set `sticky: false` if you'd rather each turn re-evaluate independently (the router may then ping-pong between cheap and reasoning turn to turn) instead of locking onto `reasoning_model` for the rest of the session after the first escalation.

## Terminal preset management

There's no `hermes router configure` wizard yet (unlike `hermes moa configure`) — add or edit presets directly under `router:` in config.yaml. Once a preset exists, `hermes model` lists it interactively under the `Model Router` provider row, and `/model <preset> --provider router` switches to it by name.

## Cost savings

The router's savings come entirely from which model actually answers a given turn: most conversational turns (acknowledgements, small lookups, routine tool calls) don't need a frontier reasoning model, so routing them to a cheap model by default — and reserving the expensive model for turns whose heuristics say they need it — cuts the blended cost per session relative to running every turn on the reasoning model. The exact savings depend on your traffic mix (how often turns trip an escalation rule) and the price gap between your configured `cheap_model` and `reasoning_model`.

## Prompt caching

Anthropic-style `cache_control` decoration is resolved once, at session/client construction time, against the preset's `cheap_model` — the model most turns actually dispatch to. This is a known v1 limitation: a turn that escalates to `reasoning_model` keeps whatever cache layout was resolved for `cheap_model`, rather than re-resolving per turn. Re-evaluating the cache policy per turn would require deciding the cheap/reasoning split *before* message decoration instead of at dispatch time, which is out of scope for this first pass.

## Notes

- Router presets are heuristic-only in v1 — there is no LLM-based classifier call deciding cheap vs. reasoning, so evaluating the heuristics never costs a model call.
- A preset's `cheap_model`/`reasoning_model` cannot be another router preset. Recursive router turns are intentionally blocked, the same way MoA blocks recursive aggregators.
- Context-window sizing for compression thresholds resolves against `cheap_model`'s window (the more conservative choice, since escalated turns use whichever real model is dispatched that turn) rather than a fixed value.
- This complements, rather than duplicates, [Mixture of Agents](./mixture-of-agents.md): MoA is a multi-model *ensemble* invoked per turn; Router is a single-model *cascade* across turns. A `reasoning_model` slot could in principle point at a stronger single model that itself gets consulted by a tool like the community [`hermes-consult-committee`](https://github.com/070freebird070-ctrl/hermes-consult-committee) plugin (model-initiated MoA escalation) — the two ideas compose rather than compete.

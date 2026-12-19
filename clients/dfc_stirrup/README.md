# Standalone Stirrup baseline

This client attaches to one operator-started DFC launch. It uses upstream
Stirrup 0.2.2 and the existing DFC policy client. The DFC agent, Harbor runner
and controller packages are independent of this environment.

**A choice can move the robot without a second click.** Start with a dedicated
simulation runtime. Use a fresh design store for a cold start, with automatic
attachment disabled in that runtime. Only one client can answer its decisions.
Using a shared store can expose prior designs and a successful `design` saves a
persistent revision. The client never starts a rollout.

## Install and test

From the DFC checkout, use Python 3.12. Omit the `anthropic` extra for OpenAI only.

```bash
python3.12 -m venv clients/dfc_stirrup/.venv
client=clients/dfc_stirrup/.venv/bin
"$client/python" -m pip install -e clients/dfc_policy_client -e 'clients/dfc_stirrup[anthropic,dev]'
"$client/python" -m pytest -q clients/dfc_stirrup/tests
```

The tests use scripted model responses and a temporary local Unix socket.
They do not require keys. The [closed-loop simulation](../../docs/harbor.md#test-both-agents-in-simulation)
also runs the session daemon, skill server, worker and recorder.

A real attachment sends the task, decision context and
tool results to the provider and can incur charges. Use `OPENAI_API_KEY` for
`openai:<model>` or `ANTHROPIC_API_KEY` for `anthropic:<model>`. OpenAI uses
Stirrup's Responses client with storage disabled. Anthropic uses Stirrup's
LiteLLM client. The client does not read the DFC key file.

## Attach manually

Save the Agent system prompt in the target runtime's dashboard first.
Stirrup reads `system_prompt.txt` beside the socket once when it attaches.
Each checkpoint uses that text verbatim. A missing or empty file prevents attachment.

Set `SIM_RUNTIME`, `LAUNCH`, `MODEL` and `CONTEXT_TOKENS` for the intended
simulation, active launch, provider-prefixed model and its context window.
The output directory must exist. The optional trace file must be new.

```bash
clients/dfc_stirrup/.venv/bin/dfc-stirrup \
  --socket "$SIM_RUNTIME/agent/agent.sock" --launch-id "$LAUNCH" \
  --model "$MODEL" --context-tokens "$CONTEXT_TOKENS" \
  --turns 32 --trajectory "$SIM_RUNTIME/$LAUNCH.atif.jsonl"
```

Add `--send-images` only when provider access to images is authorized. Both
providers can receive checkpoint images. Stirrup 0.2.2 requires text tool
results on the OpenAI Responses path. The client omits replay on this path
and marks omitted tool images with `image_omitted`. Anthropic can receive
tool images and use replay when images are enabled. Text tool results may
contain measurements and code regardless of this flag.

Each checkpoint starts a fresh upstream agent session, with a default 32-turn
limit and a 64,000-token output budget per model response. DFC supplies the
deadline, options, current context and prior skill outcome. Stirrup receives
the offered subset of `inspect`, `docs`, `source`, `design`, `check_wiring`, `check`, `simulate`
and image-enabled `replay`. The only finish tool is `choose`. A single valid
terminal choice is submitted through the DFC policy client. An expired decision
or exhausted turn budget leaves the offer unanswered. The host owns execution,
validation, stop behavior and all hardware checks.

Use `inspect(skill=…, declaration_only=True)` to read a local skill contract.
`design` accepts the [DFC declaration](../../docs/agentic-policies.md#skill-declarations)
and `check_wiring` compares one output and input without running either endpoint.
The [folder exporter](../../docs/harbor.md#portable-skill-folders) also works with
Stirrup's standard skills loader.

There is no host shell, web access tool, direct program launcher, memory opt-in,
automatic review or provider session resume. Use identical
initial stores, model, image permissions, worker revision and time limits when
comparing against DFC. Record differences in tool access and history. The
baseline tests the combined effect of these choices.

The optional ATIF v2 summary records decision IDs, tool names, errors, submitted
choices and token counts for completed model loops. It omits raw text, images
and provider reasoning. A timeout or exception can leave only earlier checkpoints.
The baseline writes this file directly. The [DFC SQLite exporter](../../docs/harbor.md)
handles the native agent's separate transcript format.

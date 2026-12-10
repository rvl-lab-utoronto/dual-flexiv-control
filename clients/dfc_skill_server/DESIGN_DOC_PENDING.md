# Pending edits to "DFC Skill Server — Design"

The Claude Docs connector was unreachable on 2026-12-10 when these were due.
Apply them to https://claude.ai/artifact/Nb9tm4ETa3VbDq79w2tFqE, then delete this file.

## Architecture (fills the pending architecture block)

```
 dfc_agent ─ writes skills, `accept` commits them ─┐
                                                    ▼
 Dashboard ── GET /status /catalog ──────────▶  Skill server  ◀── git show HEAD ── cijntje-skills
   │  ▶ Run {skill, arguments}                (127.0.0.1:28100)  ── append ──────▶ skill_runs/ledger.jsonl
   ▼                                              ▲   │ target / progress / done
 Session daemon ── check → resolved/refused ──────┘   ▼
   │ starts the run, streams from `needs`      Control service (SkillGateway)
   └──────────────────────────────────────▶   gates: well-formed · fresh · jump guard · workspace
                                                      │
                                                      ▼
                                                 Flexiv arms
```

The server never connects out and has no route that starts motion. The control
service connects to it, as it does to a pi0.5 server, only after a person presses ▶ Run.

## Lifecycle (fills the pending lifecycle block)

1. **Boot.** `dfc-skill-server` starts with the user session, reads the library at HEAD, and serves the catalog. Every 2 s it checks HEAD again; a new commit changes `catalog_digest`, and the dashboard reloads the Skill row.
2. **Choose.** The operator picks policy `skills` and a skill. The Task row follows the skill's task. Nothing moves.
3. **Check.** On ▶ Run the daemon sends `check {skill, arguments}` and gets `resolved {skill, arguments, commit, needs}`. It refuses a task mismatch, sets `policy.skill` and `policy.streams` from `needs`, and names the eval dataset after the skill.
4. **Run.** The control service sends the stream hello plus skill, arguments and commit. The server answers `accept {run_id}` and, after `start`, pushes targets through the real `Episode`. Every target passes the gates.
5. **End.** `done` (or Stop, a pedal tap, the dashboard dying and dropping its owner lease) ends the run. The server appends a ledger line with the commit, arguments, success, status and error.

| Failure | What happens |
|---|---|
| Server not running | The Skill row shows it red with the start command; ▶ Run is disabled. A start sent anyway is refused at the check. |
| Argument out of range / not a number | Refused at the check (`push_m: 9.0 m is outside [0.005, 0.05]`); the dashboard blocks non-numbers before sending. |
| HEAD moved between check and hello | The server refuses the hello; nothing moves. Press ▶ Run again. |
| Skill for another task | The daemon refuses the start: pick that task. |
| Skill declares a stream field this control service lacks | The daemon refuses the start, naming the field. |
| Server busy with another run | Refused with the running skill's name. |
| Target jumps / is stale / leaves the workspace | Rejected by the control service's gates, as for any stream policy; the run ends. |
| Server dies mid-run | The gateway sees the socket close and the run ends, as for any stream client that disconnects (not yet exercised with the skill server). |
| Dashboard dies mid-run | The owner lease stops the run (unchanged). |

## Corrections to the existing text (what the build settled)

- Package `clients/dfc_skill_server`, command `python -m dfc_skill_server`, unit `dfc-skill-server`, log `runtime/skill_server/server.log`.
- The daemon's start command carries the choice as `launch: {"skill", "arguments"}`.
- Ledger: `runtime/skill_runs/ledger.jsonl`, run folders `runtime/skill_runs/<run_id>/`.
- The resolved answer does not echo parameters-file values; only operator and literal arguments come back. The server fills parameters at run time from the same commit.
- Per-task `kind: stream` configs (`wooden_jenga*`) are hidden from the Run row but kept on disk until a dry run through the skill server has worked; their tests still use them.
- The agent's `--runner server` is retired; `--runner direct` is the default.

## Comment to leave (one, anchored on the operator-arguments paragraph)

> Assumption to confirm: an operator argument with a default (for example `max_tests=9`) wins over the same key in the parameters file. Should the parameters file win instead when the operator leaves the field blank?

## Failed runs (2026-12-10; add to the lifecycle's Run step)

A skill that raises, or a run the server breaks off (stale telemetry, a rejected
target, shutdown), ends with `done` carrying `error`. The control service reports
the run as failed with that error: `last_outcome {outcome: failed, error, skill}`
in `session.json`, an error dialog and a red banner in the Run area, and a red
"Last run" line in the Skill row. A skill run that ends without `done`
(disconnect, silence, the time limit) is failed as well; the operator's stop is
not. The episode recorded up to the failure is still saved, marked as a failed
run (`rollout.failed`, `rollout.failure`) with no automatic success label: it is
not a trial of the task, so only a person labels it (user's choice, 2026-12-10).

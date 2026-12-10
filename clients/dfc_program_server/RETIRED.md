# Retired 2026-12-10

Replaced by `clients/dfc_skill_server` (same port, 28100). Skills now live in the
cijntje-skills repository and are launched from the dashboard's Skill row; see
`clients/dfc_skill_server/README.md` and the design doc "DFC Skill Server — Design".

Kept (never committed) for reference only. Nothing starts it: the
`dfc-program-server` user unit is disabled. `retired_dashboard/` holds the
dashboard Program panel and its test that went with it.

Still imported: `clients/dfc_agent` borrows `dfc_program_server.execute` and
`dfc_program_server.rig` (its `--runner direct` path), so keep `src/` on the agent's
PYTHONPATH until those move into the agent or the skill server. The agent's
`--runner server` is refused with a message.

# Streamlit dashboard: removed

The Streamlit dashboard was stopped on December 9, 2026 and its code was removed
on December 10, 2026. There is one dashboard now:

- Package: `src/dual_flexiv_control/dashboard/` (NiceGUI page, the modules it
  calls, and the session facade). The former `nicegui_dashboard/` package was
  merged into it.
- Command: `dfc-dashboard` (`dashboard/launch.py`). `dfc-dashboard-ng` no longer
  exists in `pyproject.toml`.
- On the rig: `runtime/start_rig_dashboards.sh <rig>` starts the user unit
  `dfc-dashboard-rig` on port 8504.

Removed: `dashboard/app.py` (the Streamlit page), the Streamlit launcher, the
`streamlit` dependency, the tests of Streamlit widgets, and `docs/nicegui-parity/`
(the tool that compared the two pages). The value-only functions the new page
used to take out of `app.py` are now in `dashboard/logic.py`. All of it is still
in git history on the `nicegui-dashboard` branch.

The code lives in the `nicegui-dashboard` worktree and branch, which keep their
names. The desktop launcher `~/bin/launch-dfc-platform-DEPRECATED.sh` only opens
`http://localhost:8504`.

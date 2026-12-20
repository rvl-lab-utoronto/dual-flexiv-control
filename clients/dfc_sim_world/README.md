# dfc_sim_world

The simulated table of a DFC rig: both Rizon 4s arms, the GN01 jaw, the table,
the blocks and the static stereo camera, in
[RoboSimStudio](https://github.com/robosimstudio/robosimstudio).

It runs under its own interpreter and imports nothing from DFC. The rig side
(`dual_flexiv_control.real2sim.tower_world`) writes `world.json` and exchanges
joints, jaw state and camera frames with it through files in one folder; see
[the simulated table](../../docs/agentic-policies.md#simulated-table).

## Install

```bash
uv venv --python 3.12 ~/dfc-sim/.venv
```

```bash
uv pip install --python ~/dfc-sim/.venv/bin/python "robosimstudio @ git+https://github.com/robosimstudio/robosimstudio"
```

Set `DFC_SIM_PYTHON` if the interpreter lives elsewhere. It needs a CUDA GPU.

## Programs

| Program | Does |
| --- | --- |
| `python -m dfc_sim_world.server --world <folder> --port 8506` | Serve one table in real time, with its viewer page. Started by `scripts/sim_studio.py` and `scripts/sim_tower.py`. |
| `python -m dfc_sim_world.sample <request.json> <reply.json>` | Drop layouts and report where they come to rest, with an optional camera picture. |

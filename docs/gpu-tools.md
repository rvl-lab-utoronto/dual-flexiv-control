# GPU planning, SAM3 tracking and Molmo

Use `docs(topic="robot.tools")` in the DFC agent. Expand `tools.sam3`,
`tools.molmo`, `tools.curobo` or `tools.cutamp` for methods. The same
clients are available as `robot.tools` in inspection and policy code.
The host chooses the endpoints. Frozen checks have no model servers.

## How the host loads tools

The skill server starts the lightweight `dfc-tool-manager` user service and a
separate FastFoundationStereo service. The manager owns the loopback endpoints
below. It launches each worker with the tool's Python environment and exchanges
NumPy arrays over a private pipe. Starting the agent image loads no models.

| Tool | Port | When loaded | GPU budget |
| --- | ---: | --- | ---: |
| FastFoundationStereo | 28093 | Resident for live depth | Outside the manager |
| SAM3 text, point, box and tracking | 28091 | Prewarm at rollout start or load on first use | 10 GiB |
| FoundationStereo | 28092 | First use | 9 GiB |
| Molmo2 | 28194 | First use in a separate CPU process | CPU only |
| cuRobo | 28195 | First use | 6 GiB |
| cuTAMP | 28196 | First use | 10 GiB |

The GPU budgets are admission estimates. Before loading a worker the manager
checks GPU 0 with `nvidia-smi`, leaves 2 GiB free and accounts for potential
growth of workers it already owns. It caps the PyTorch allocator for each
child. Other applications and non-PyTorch allocations can still change the
available memory. The manager only stops its own children.

The manager serializes GPU calls and evicts the least recently used eligible
worker first. Molmo runs independently. A live SAM3 tracker pins the shared
model until close or 120 seconds of inactivity. If memory remains insufficient,
the request fails and the tracker stays alive. Idle workers exit after 180
seconds, checked every five seconds. Repeated calls can reuse workers across
episodes. A failed worker restarts on the next request. A failed call is never
automatically replayed by the manager.

## Health and cold starts

Check a port without loading the model. A managed service that answers with
`state: cold` and `ready: false` is listening and can load on demand.

```bash
systemctl --user status dfc-tool-manager.service
curl -fsS http://127.0.0.1:28091/health
journalctl --user -u dfc-tool-manager.service -n 50
```

Loading can take several seconds. The host starts a background SAM3 warmup
after a rollout is accepted. The first request waits if warmup is still in
progress. Plan for cold starts in inspection before time-sensitive actions.
To prewarm a specific model manually, post to its loopback port.

```bash
curl -fsS -X POST http://127.0.0.1:28091/warmup
```

The skill service drop-in selects a space-separated list in
`DFC_TOOL_PREWARM`. An empty value disables automatic prewarming.
The manager accepts `--idle-seconds` and `--reserve-mib`. Its launcher uses
`~/dfc-perception` and `~/dfc-gpu` by default.

## Deployment and offline checks

The installed user service files come from `deploy/`. To install on a
provisioned host, confirm the rig is idle, check that the skill server uses
an agent image with the tool clients, and stop any legacy standalone SAM3 and
full stereo units occupying the managed ports. Keep the fast depth service
running. A service restart drops open tracker sessions.

```bash
units="$HOME/.config/systemd/user"
install -d "$units/dfc-skill-server.service.d"
install -m 0644 deploy/dfc-tool-{manager,foundationstereo-fast}.service "$units/"
install -m 0644 deploy/dfc-skill-tools.conf "$units/dfc-skill-server.service.d/tools.conf"
systemctl --user daemon-reload
systemctl --user restart dfc-tool-manager.service dfc-skill-server.service
```

The following checks exercise real services using a sample truck image and
synthetic robot states. They may evict idle models. They issue no robot commands.

```bash
PYTHONPATH=src .venv/bin/python scripts/check_gpu_tool.py sam3 --port 28091
PYTHONPATH=src .venv/bin/python scripts/check_gpu_tool.py molmo
PYTHONPATH=src .venv/bin/python scripts/check_gpu_tool.py curobo
PYTHONPATH=src .venv/bin/python scripts/check_gpu_tool.py cutamp
```

## Images and tracking

Use RGB uint8 arrays with pixel coordinates (column, row). Masks, xyxy
boxes and scores share the same leading instance dimension.

```python
sam = robot.tools.sam3
point = robot.tools.molmo.point_prompt(rgb, "the plug")
if point is not None:
    candidates = sam.segment_point(rgb, *point)
    if len(candidates.scores):
        refined = sam.segment_box(rgb, candidates.boxes[0], point=point)
answer = robot.tools.molmo.query("What is blocking the socket?", rgb)
visible = robot.tools.molmo.query_yes_no("Is the socket visible?", rgb)
```

`sam.track(frames, "plug")` returns the last result for a finite iterable
and closes the session. For intermediate measurements, seed with text,
`box=` or `point=` and feed ordered frames at the same resolution.

```python
token, initial = sam.tracker_init(first_rgb, "plug")
try:
    for frame in remaining_frames:
        observation = sam.tracker_update(token, frame)
        if not len(observation.masks):
            break
finally:
    sam.tracker_close(token)
```

The service retains the seed and up to 32 recent frame outputs. It accepts
four concurrent sessions and reaps sessions idle for 120 seconds on the
next request. Do not reuse handles across server restarts. A high object
score alone cannot confirm identity after occlusion.

The local Molmo service uses Molmo2-4B BF16 on CPU. Alternatively launch
`dfc-tool-server --tool molmo --port 28194 --molmo-base-url http://127.0.0.1:8122/v1 --molmo-model allenai/Molmo2-8B`
for a separately hosted OpenAI-compatible model. Missing points return
`None` and ambiguous yes/no answers raise a tool error.

## Planning scope

The GPU planners generate single-arm proposals only. The local example
uses a right Rizon4s with a wrist camera, fixed 75 mm GN01 opening and
an assumed grasp center 183 mm along flange Z. These values describe the
synthetic check. Verify the tool calibration for a particular setup.

Use radians, metres and 4×4 transforms in the configured arm's base.
The service rejects a side mismatch. Only explicit obstacles and the
model's approximate spheres participate. Include the table, other arm
and fixtures as appropriate. The calibrated DFC planner and workspace
gate remain authoritative. Review the complete motion against the rig
and retime it before use. No method sends actions.

```python
c = robot.tools.curobo
q = robot.q("right")
targets = [tcp @ np.linalg.inv(T_flange_tcp) for tcp in tcp_candidates]
ik = c.batch_grasp_feasibility("right", q, targets, obstacles=boxes)
feasible = [p for p, ok in zip(targets, ik["feasible"]) if ok]
if feasible:
    proposal = c.plan_to_grasp_poses("right", q, feasible, obstacles=boxes)
```

- `solve_ik` and `batch_grasp_feasibility` check flange targets.
  `plan_to_pose` and `plan_to_grasp_poses` return timed joint samples.
  `plan_grasp_motion` adds an approach and a separate retract path.
- `plan_linear` and `plan_directed_linear` use batched IK at up to 5 mm
  intervals with fixed orientation. They return untimed waypoints.
- `cloud_to_attachment(points, flange_pose)` uses DFC's CPU sphere fit
  in the flange frame. Exclude the carried object from static boxes.
  Pass the result to `plan_with_grasped_object` or
  `validate_joint_trajectory_grasped`. Both validation methods, including
  `validate_joint_trajectory_robot`, check individual samples only.
- `robot.tools.cutamp.plan("right", q, objects, surfaces, {0: 0}, obstacles=boxes)`
  asks cuTAMP to place object zero on surface zero. Each list uses
  `{"pose": T, "size": full_xyz_lengths}` boxes. Use horizontal,
  axis-aligned supports. Start with `motion=False` for feasibility.
  Check `satisfying` before reading a successful motion result. The
  `ends` array contains exclusive segment ends in `q`, `dt` is per
  segment and `events` contains row offsets paired with close (1) or
  open (0). Gripper events are proposals. Optimization is stochastic.

## Model and environment provenance

The planning environment uses PyTorch 2.8.0 cu128, CUDA 12.8, cuRobo
v0.7.8, Warp 1.12.1, PyArrow 18.1.0 and NVlabs/cuTAMP at
`7932e6cf0ee216331e37e06b60f18bb8b3ec1fbd`. The planner and Molmo
virtual environments reuse installed libraries from the perception
environment. SAM3 uses revision `31cb7e624e4fe95301b1be1d4e809111593d2e45`.
Molmo uses Transformers 5.27.1 and local safetensors converted from
`allenai/Molmo2-4B` revision `042abfa7a38879a376cec03d949eff0aefaa0600`.

The adapter script updates a dedicated source checkout of cuTAMP at the
pinned revision. The model generator uses the DFC URDF and collision
hulls and stores the URDF's absolute path. Regenerate when the checkout
moves or the tool changes.

```bash
.venv/bin/python scripts/enable_cutamp_rizon.py ~/dfc-gpu/cuTAMP
.venv/bin/python scripts/build_rizon_curobo.py ~/dfc-gpu/open.json \
  --side right --wrist-camera --width .075 --tcp-z .183
```

For a different model select the JSON with `DFC_GPU_ROBOT_MODEL` and
supply the same file to the check script with `--model`.

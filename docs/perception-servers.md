# Perception tool servers

`run(robot)` programs reach three models through `robot.tools`. Each is its own
process, serving one model over HTTP on this machine's loopback. None of their
dependencies are in the robot or dashboard environment.

| Tool | Port | What it returns | Time per call (1280 x 720, RTX 5090) |
| --- | --- | --- | --- |
| `robot.tools.sam3(image, prompt, threshold=)` | 28091 | masks, boxes, scores | about 75 ms |
| `robot.tools.foundationstereo(left, right, focal_length_px=, baseline_m=)` | 28092 | disparity, valid, depth | about 750 ms |
| `robot.tools.foundationstereo_fast(...)` | 28093 | the same | about 40 ms |

`foundationstereo_fast` is Fast-FoundationStereo: the same call and result as
`foundationstereo`, about eighteen times quicker. On the stored demo frames its
depth differs from the full model's by a median of 0.5 mm over the image and
about 1 mm on the foam blocks; the largest differences are at depth edges. Use
it where a program looks often, and the full model where one measurement
decides a grasp.

## Using perception during inspection

In `inspect(code=...)`, use `tools.sam3`, `tools.foundationstereo`, and
`tools.foundationstereo_fast` with the same arguments and result fields as
the skill calls above. Use `docs(topic="tools")` to list them. The host
forwards calls to its configured services. The workspace
has no direct network access or motion commands.

```python
rgb = streams.image("cam/static/left", max_age_s=1.0)
if rgb is not None:
    blocks = tools.sam3(rgb, prompt="wooden block", threshold=0.32)
    show(np.where(blocks.masks.any(axis=0)[..., None], rgb, rgb // 4))
```

Use uint8 RGB images up to 1280 × 720. For stereo, use a pair from the same
capture. Pass both `focal_length_px` and `baseline_m` for metric depth.
For existing depth without new inference use `streams.image("cam/static/depth")`.
The 120-second cell deadline includes model latency.

## Running them

The [host tool manager](gpu-tools.md#how-the-host-loads-tools) owns the SAM3
and full FoundationStereo ports. They share GPU capacity with the planners
and load on demand. The timings above measure warm models. Fast stereo runs
independently for the camera depth streams. The skill service starts both
user services. Use these read-only checks to inspect the live installation.

```bash
systemctl --user is-active dfc-tool-manager.service dfc-tool-foundationstereo-fast.service
curl -fsS http://127.0.0.1:28091/health
curl -fsS http://127.0.0.1:28092/health
curl -fsS http://127.0.0.1:28093/health
```

A cold managed worker loads on its next call. The older
`~/dfc-perception/serve.sh start` tries to launch standalone services on
the same ports and conflicts with the managed installation.

## What is in `~/dfc-perception`

- `venv/`: Python 3.12, torch 2.8.0 for CUDA 12.8. `build_env.sh` rebuilds it.
- `repos/`: upstream `sam3`, `FoundationStereo` and `Fast-FoundationStereo`.
- `weights/sam3/sam3.pt` and `weights/foundationstereo/`: copied from borabora,
  where the servers ran until 2026-12-08.
- `weights/fast_foundationstereo/`: `nvidia/c-fast-foundationstereo` from
  Hugging Face, the checkpoint NVIDIA licenses for commercial use. The
  FoundationStereo weights and both stereo codebases are under NVIDIA's
  research licences.

## The fast model's settings

The fast depth service starts it with `--scale 0.5 --max-disp 256 --iters 8 --warmup 720x1280`.

- `--scale 0.5` matches at half size and returns disparity at full size, in
  full-size pixels. At full size a call takes about 140 ms.
- `--max-disp` is the largest disparity the model can report, in pixels of the
  scaled image: 256 at half size is 512 px of the camera image. Anything nearer
  comes back too far away. On this rig the table is at 200 to 260 px and the
  gripper above it reaches 440 px; 192 put the gripper 4 cm too far.
- `--warmup` runs one blank pair before serving. Without it the first call
  takes two to four seconds.

The fast checkpoint is a whole pickled model, so loading it runs code from the
file. Serve only checkpoints from NVIDIA.

## Two things that made calls slow

Both were found with the 25 ms fast model taking 930 ms a call, and are fixed in
`tools/transport.py` and `tools/server.py`:

- Requests and replies were deflated. Compressing a camera pair cost several
  hundred milliseconds; they are now stored uncompressed. Old compressed
  payloads still decode.
- The model ran on the HTTP handler's thread, which is new for every request,
  and the GPU libraries set themselves up again in each new thread. One
  long-lived thread now runs the model.

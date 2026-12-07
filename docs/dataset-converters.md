# Dataset converter architecture

## Goal

Convert committed DFC episodes without coupling collection or policy execution to
every target format. Source datasets remain read-only. Conversion runs offline,
uses explicit semantic transforms, writes to a temporary destination, validates
the result, and only then promotes it to the requested output path.

The initial target is [OopsieData's `oopsiedata_format_v1`](https://oopsie-data.com/format/),
but the boundary must also support future RLDS, standalone HDF5, and LeRobot
version adapters.

## Foundation now present

`dual_flexiv_control.datasets` provides:

- `EpisodeRef(dataset_path, repo_id, episode_index)`: the canonical lightweight
  identity used by Storage, replay, teaching, conversion jobs, and provenance.
- `EpisodeData`: every source frame and feature plus tasks, DFC annotations,
  source-native metadata, and external assets such as finalized MP4s.
- `EpisodeReader`: the source-adapter contract.
- `LeRobotEpisodeReader`: a local-only LeRobot adapter. With
  `decode_videos=False`, it reads numeric/tabular data without decoding videos
  and exposes the original MP4s as `EpisodeAsset`s.
- `EpisodeSink` and `convert_episodes`: ordered conversion orchestration with
  transforms, duplicate protection, a result summary, and best-effort sink abort
  without masking the original failure.
- `DfcGripperPositionTransform`: retains the normalized source action and adds
  absolute GRAV/GN01 opening-width commands in metres. Stock endpoints are
  0.100 m open and 0.000 m closed; live per-side endpoints can override them.
- `OopsieSink`: writes `oopsiedata_format_v1` with the official conversion
  helpers and runs the official validator before promoting its output.
- `export_lerobot_subset`: creates a self-contained, reindexed LeRobot dataset
  from any selected subset without modifying the source.

Replay's per-frame dictionaries are intentionally not part of this boundary;
they rename/select fields for visualization and are therefore lossy.

## Pipeline

```text
episode selection
    -> EpisodeRef[]
    -> source EpisodeReader
    -> EpisodeData
    -> zero or more explicit semantic transforms
    -> target EpisodeSink
    -> target validator
    -> atomic destination promotion
```

Readers handle physical source layout only. Transforms handle semantics such as
DFC named-vector slicing, arm ordering, units, and rotation representation.
Sinks handle target files, target metadata, and atomicity. This keeps an Oopsie
dependency out of DFC's normal collection/eval processes.

## Planned modules

```text
src/dual_flexiv_control/datasets/
    model.py                 # implemented: EpisodeRef/Data/Asset contracts
    lerobot.py               # implemented: source adapter
    lerobot_export.py        # implemented: valid selected-episode subsets
    conversion.py            # implemented: orchestration and sink contract
    transforms/
        dfc.py               # implemented: normalized gripper -> GRAV width
    sinks/
        oopsie.py            # implemented: validated HDF5 + video assets
        episode_archive.py   # optional import/export for DFC portable archives
    cli.py                   # explicit built-in format selection
```

Format adapters will be selected by an explicit CLI mapping, not import-time
plugin discovery. Optional packages (`h5py`, `oopsie-data-tools`, RLDS) should be
loaded only by the selected adapter.

## CLI plan

Add a `dfc-dataset` entry point after the first sink exists:

```bash
dfc-dataset inspect --dataset datasets/dfc/replug_eval
dfc-dataset convert \
  --from lerobot \
  --to oopsie \
  --dataset datasets/dfc/replug_eval \
  --episodes all \
  --output converted/oopsie/replug \
  --robot-profile robot_profiles/dual_rizon.yaml
```

Lab credentials remain in Oopsie's contributor configuration; they must not be
placed in command history, conversion manifests, or DFC metadata. Conversion
uses the configured lab ID and the cluster-auth username as the operator name,
while upload stays an explicit Oopsie CLI action.

The standalone CLI remains planned. The Storage tab now exposes a bounded
dashboard workflow: select
episodes, choose `LeRobot` or `HDF5 (OopsieData)`, build the archive, then stream
it through the existing download server. Temporary exports are process-owned and
the source dataset stays read-only. The Oopsie operator identity is displayed
read-only and comes from the same username as the cluster SSH authentication.

Selected episodes can also be reviewed beside the download control. DFC embeds
the installed OopsieData annotator page itself, including its episode tree,
multi-video controls, tooltips, conditional questions, completeness ticks,
autofill, navigation, and save behavior. Because that application is HDF5-only,
DFC first runs the same full Oopsie conversion and validation used for HDF5
downloads, then gives the annotator those disposable episodes. The UI therefore
receives the real task, robot profile, state/action tensors, and linked videos its
info panel expects. Native saves are mirrored atomically into `meta/dfc.json`;
source Parquet and video files stay read-only. Each cluster-auth user gets the
actual `episode_annotations/<username>` attr map, so users do not overwrite each
other.

## DFC to Oopsie mapping

Oopsie stores one HDF5 file per episode and external MP4s. Its official
[conversion guide](https://oopsie-data.com/conversion/) recommends writing via
`oopsie_data_tools.utils.conversion_utils` and then running
`oopsie-data validate`.

| Oopsie field | DFC source | Rule / open issue |
|---|---|---|
| `language_instruction` | LeRobot episode tasks, then DFC task metadata | Require exactly one non-empty instruction or an explicit override. |
| `episode_id` | `EpisodeRef` plus optional DFC `run_id` | Generate a deterministic, portable ID and reject collisions in one output session. |
| `timestamp` | eval `recorded_at` | Parse the UTC annotation. LeRobot frame timestamps are relative and must not be presented as Unix time. Legacy demos without wall-clock metadata need an explicit policy rather than a fabricated time. |
| `robot_profile` | operator-supplied Oopsie profile | Validate camera names, joint names, control frequency, state keys, and action space against the actual DFC episode before writing. |
| `observations/robot_states/joint_position` | named `observation.state` entries `<side>.q.<joint>` | Concatenate arms in profile order, not incidental dictionary order. |
| other robot state keys | other named DFC state signals | Write only keys declared by the profile and actually present. Never synthesize zeros for a declared state. |
| `actions/joint_position` | named action entries `<side>.q_d.<joint>` | Valid only for absolute joint-position episodes. |
| `actions/joint_velocity` | named action entries `<side>.dq_d.<joint>` | Valid only for velocity episodes. |
| Cartesian actions | named Cartesian action layout | Convert rotation to scalar-last quaternion for position actions; reject unknown representations. |
| gripper action | `<side>.gripper` | Convert DFC's closed fraction with `width = open + value * (closed - open)`. Stock GRAV/GN01 uses 0.100 m open and 0.000 m closed. The normalized source remains intact and the exact per-side endpoints are recorded in transform history. |
| gripper state | measured `<side>.gripper.0` or `observation.gripper_position` | Must be physical opening width in metres. A commanded width is not substituted for a missing measurement; legacy `q`-only episodes are rejected for Oopsie export and remain downloadable as LeRobot. |
| `observations/video_paths/*` | `EpisodeData.assets` | Copy each finalized MP4 beside the HDF5 and write a relative path. Camera keys must match the supplied profile. |
| human annotation | `meta/dfc.json` episode `episode_annotations.<cluster-user>` | Store the exact native HDF5 attr map: `schema`, `source`, `timestamp`, `success`, `episode_description`, `taxonomy_schema`, serialized `taxonomy`, and `additional_notes`. Export copies it directly onto `episode_annotations/<username>`. |
| DFC rollout metric | `meta/dfc.json` episode `metrics.success` | Keep it as DFC evaluation metadata. When annotation opens, use it to preselect success/failure in that disposable Oopsie workspace; do not create a source human annotation until the annotator saves. Generic Oopsie export never stamps it into a human subgroup. |
| policy identity | DFC episode `policy` metadata | Use it when constructing/selecting the Oopsie robot-policy profile and retain full source metadata in the conversion manifest. |

Raw predictions, inference indices, controller commands, and other DFC-specific
eval columns have no Oopsie v1 destination. They remain in a sidecar conversion
manifest with the source reference and schema hash; omission from HDF5 must be
reported, never silent.

## Oopsie implementation status

Implemented now:

1. The dashboard extra installs `oopsie-data-tools`; the sink uses its root,
   action, state, video, annotation, robot-profile, and validation APIs.
2. DFC joint columns and GRAV opening widths are derived from recorded feature
   names, with explicit arm ordering and strict action-kind checks.
3. MP4s are linked or copied without re-encoding, and the official validator
   checks encoding, resolution, frame count, duration, profile, and arrays.
4. Each export is built in a temporary directory and promoted only after
   validation. Existing destinations are never overwritten.
5. `conversion-manifest.json` records source references, transforms, omissions,
   annotation presence, and validation outcome without contributor tokens.
6. Storage embeds OopsieData's official annotation application. It operates on
   fully converted, officially validated disposable HDF5 episodes; native
   per-annotator attrs are synchronized into DFC's sidecar and copied directly on
   export. DFC eval success remains separate, but is supplied as the initial
   outcome in the disposable annotation UI; it becomes a human annotation only
   after the annotator saves through that UI.

Remaining work is broader golden coverage (bimanual, velocity control, camera
failures, and partial rollouts), persistent progress/cancellation for large
dashboard exports, optional explicit video re-encoding, and the standalone CLI.

## Scaling and safety

`EpisodeData` is an eager per-episode representation. The Oopsie path should use
`LeRobotEpisodeReader(decode_videos=False)`, so videos remain external and only
tabular columns occupy memory. If numeric episodes grow beyond practical memory,
extend the reader with projected/chunked frame iteration without changing
`EpisodeRef` or sink semantics.

Conversion must never mutate or delete the source dataset. Destination cleanup
is limited to a converter-owned temporary directory, and sinks must implement
`abort()` so a failed read, transform, write, or validation leaves no output that
looks complete.

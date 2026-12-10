"""Long-lived Viser server that directly consumes shared-memory streams."""

from __future__ import annotations

import atexit
import logging
import math
import multiprocessing as mp
import os
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..cameras import reshape_stream_frame
from ..process import ProcessNode
from ..process import run_node
from ..process import stop_on_parent_exit
from ..session import read_state
from ..streams import RegistryEntry
from ..streams import StreamReader
from ..streams import StreamRegistry
from ..visualization import geometry
from ..visualization import schema
from .client import HIDDEN_PANEL_LABEL
from . import wrist_cloud
from .layers import WRENCH_STREAM
from .. import last_seen
from .client import create_live_server
from ..scene_depth import back_project, load_calibration
from ..workspace_scene import revision
from .view import ViserLiveView

log = logging.getLogger(__name__)

# A live viewer is deliberately lossy and non-authoritative. It observes the
# newest ring values slowly; recording/control retain their native rates.
DEFAULT_VIEWER_RATE_HZ = 3.0
DISCOVERY_PERIOD_S = 1.0
MIN_STALE_AFTER_S = 5.0
STALE_PERIODS = 10.0
STARTUP_TIMEOUT_S = 60.0
FACTR_MAX_AGE_S = 0.5


def _run_isolated(node: ProcessNode, stop_event) -> None:
    # This service deliberately owns a separate session, so watch the
    # multiprocessing parent sentinel instead of relying on signal propagation.
    stop_on_parent_exit(stop_event)
    try:
        os.setsid()
    except (AttributeError, OSError):
        pass
    run_node(node, stop_event)


class ViserConsumer(ProcessNode):
    """Serve Viser and sample typed producer streams at the viewer rate."""

    def __init__(
        self,
        runtime_dir: str,
        stream_names: list[str],
        host: str,
        port: int,
        command_queue,
        ready_event,
        startup_queue,
        *,
        rate_hz: float = DEFAULT_VIEWER_RATE_HZ,
        cameras: dict | None = None,
        factr_urdfs: dict | None = None,
        factr_max_age_s: float = FACTR_MAX_AGE_S,
        scene_cloud=None,
        scene_cloud_note: str = "",
        scene_geometry_file: str = "",
        wrist_cameras: dict | None = None,
        scene_camera_views: dict | None = None,
    ) -> None:
        self.name = "viser-consumer"
        # {camera: [views]} of the rig: what the static calibration is re-read against
        # when its file changes (``cameras`` above is display metadata, not the rig's).
        self.scene_camera_views = dict(scene_camera_views or {})
        self.scene_cloud, self.scene_cloud_note = scene_cloud, scene_cloud_note
        self.scene_geometry_file = scene_geometry_file
        self._scene_cloud_enabled = scene_cloud is not None
        self._geometry_revision = None
        # {name: {"side", "hfov_deg"}}; their poses on the flange come from the calibration file.
        self.wrist_cameras = wrist_cameras or {}
        self._wrist_extrinsics = wrist_cloud.Extrinsics(scene_geometry_file)
        self._wrist_t_ns: dict[str, int] = {}
        self._cloud_t_ns = None
        self.runtime_dir = os.path.abspath(runtime_dir)
        self.stream_names = list(stream_names)
        self.host, self.port = host, int(port)
        self.command_queue = command_queue
        self.ready_event, self.startup_queue = ready_event, startup_queue
        if not math.isfinite(rate_hz) or rate_hz <= 0:
            raise ValueError(f"Viser viewer rate must be finite and positive, got {rate_hz}")
        self.rate_hz = float(rate_hz)
        self.cameras = cameras or {}
        self.factr_urdfs = factr_urdfs or {}
        self.factr_max_age_s = float(factr_max_age_s)
        self.routes = {name: schema.parse_stream_name(name) for name in self.stream_names}

    def run(self, stop_event) -> None:
        view = None
        try:
            import viser

            server = create_live_server(
                viser,
                host=self.host, port=self.port,
                label=HIDDEN_PANEL_LABEL, verbose=False,
            )
            view = ViserLiveView(
                server, self.rate_hz, factr_urdfs=self.factr_urdfs,
                cameras=self.cameras,
            )
        except Exception as exc:
            self.startup_queue.put(repr(exc))
            self.ready_event.set()
            raise
        self.ready_event.set()
        view.scene_cloud_status = self.scene_cloud_note

        readers: dict[str, StreamReader] = {}
        attached_run = None
        last_seq: dict[str, int] = {}
        newest: dict[str, tuple[np.ndarray, int]] = {}
        horizon_paths: dict[str, np.ndarray] = {}
        next_discovery = 0.0
        period = 1.0 / self.rate_hz

        try:
            while not stop_event.is_set():
                tick = time.monotonic()
                self._drain_commands(view)
                state = read_state(self.runtime_dir)
                view.update_session(state)

                if not readers or tick >= next_discovery:
                    next_discovery = tick + DISCOVERY_PERIOD_S
                    self._follow_workspace(view, state)
                    candidate = self._newest_live_run()
                    if candidate is None:
                        self._close_readers(readers)
                        readers, attached_run = {}, None
                        newest.clear()
                        horizon_paths.clear()
                        last_seq.clear()
                        view.detach_run()
                    else:
                        run_id, entries = candidate
                        if run_id != attached_run:
                            self._close_readers(readers)
                            readers, attached_run = {}, run_id
                            newest.clear()
                            horizon_paths.clear()
                            last_seq.clear()
                            view.attach_run(run_id)
                        self._sync_readers(readers, entries, newest, last_seq)

                lost = []
                for name, reader in list(readers.items()):
                    route = self.routes[name]
                    try:
                        samples = reader.latest()
                    except Exception as exc:  # noqa: BLE001 - producer may be exiting
                        log.debug("Viser consumer lost %s: %s", name, exc)
                        lost.append(name)
                        continue
                    if samples.n == 0:
                        continue
                    seq = int(samples.seq[-1])
                    if last_seq.get(name) == seq:
                        continue
                    last_seq[name] = seq
                    value, t_ns = np.asarray(samples.newest).copy(), int(samples.newest_t_ns)
                    # Keep the producer contract beside the value. Rendering
                    # must never recover dimensions from this process's rig config.
                    newest[name] = value, t_ns, reader.entry
                    if route.kind == "horizon" and route.signal == "q_horizon":
                        horizon_paths[route.side] = self._latest_timestamp_group(reader)

                for name in lost:
                    reader = readers.pop(name)
                    reader.close()
                    newest.pop(name, None)
                    last_seq.pop(name, None)

                self._readers = readers             # joint history for the wrist clouds
                self._render_scene(view, newest, horizon_paths, state)
                elapsed = time.monotonic() - tick
                stop_event.wait(max(0.0, period - elapsed))
        finally:
            self._close_readers(readers)
            if view is not None:
                view.close()

    def _render_scene(self, view, newest, horizon_paths, state) -> None:
        now_ns = time.monotonic_ns()
        follower_q, follower_eef, command_q, factr_q = {}, {}, {}, {}
        target_q, target_eef = {}, {}
        for side in schema.SIDES:
            q = newest.get(f"{side}/q")
            if q is not None:
                follower_q[side] = q[0]
            eef = newest.get(f"{side}/eef")
            if eef is not None:
                follower_eef[side] = eef[0][:3]
            leader = newest.get(f"factr/{side}")
            if leader is not None and now_ns - leader[1] <= self.factr_max_age_s * 1e9:
                # FACTR's producer contract is arm joints followed by gripper.
                command_q[side] = leader[0][:-1]
            model = newest.get(f"factr/telemetry/{side}/model_q_rad")
            if model is not None and now_ns - model[1] <= self.factr_max_age_s * 1e9:
                factr_q[side] = model[0]
            horizon = newest.get(f"eval/{side}/q_horizon")
            if horizon is not None:
                target_q[side] = horizon[0]
            eef_horizon = newest.get(f"eval/{side}/eef_horizon")
            if eef_horizon is not None:
                target_eef[side] = eef_horizon[0][:3]

        if len(follower_q) < len(schema.SIDES) and getattr(self, "runtime_dir", None):
            cache = self.__dict__.get("_last_seen")
            if cache is None:
                cache = self.__dict__["_last_seen"] = last_seen.Cache(self.runtime_dir)
            view.scene.last_seen = cache.current()
        view.scene.update_followers(follower_q)
        # Measured gripper state is [width_m, force_N, is_moving]; an arm whose
        # gripper has not been set up publishes nothing and keeps its last pose.
        view.scene.update_gripper_widths({
            side: float(newest[f"{side}/gripper"][0][0])
            for side in schema.SIDES if newest.get(f"{side}/gripper") is not None
        })
        view.scene.update_wrench(follower_eef, {
            side: newest[f"{side}/{WRENCH_STREAM}"][0]
            for side in schema.SIDES if f"{side}/{WRENCH_STREAM}" in newest
        })
        view.scene.update_commands(command_q)
        view.scene.update_factr(factr_q)
        phase = (state or {}).get("phase") or (state or {}).get("state")
        # Collection publishes its configured episode start_qpos on the joint
        # target stream, so it uses the same purple ghost as eval/skill intent.
        if phase in ("collection", "eval", "skill"):
            view.scene.update_targets(
                target_q, follower_q, q_paths=horizon_paths,
                target_eef=target_eef, real_eef=follower_eef,
            )
        else:
            view.scene.clear_targets()
        self._render_depth(view, newest)
        self._render_scene_cloud(view, newest)
        self._render_wrist_clouds(view, newest)

    def _render_wrist_clouds(self, view, newest) -> None:
        """Draw each wrist camera's depth on its arm, where a calibrated pose exists."""
        if not getattr(self, "wrist_cameras", None):
            return
        extrinsics = self._wrist_extrinsics.current()
        notes = []
        for name, meta in self.wrist_cameras.items():
            entry = extrinsics.get(name)
            color = newest.get(f"cam/{name}/{meta.get('image', 'color')}")
            depth = newest.get(f"cam/{name}/{meta.get('depth', 'depth')}")
            if entry is None:
                view.scene.wrist_clouds.hide(name)
                notes.append(f"`{name}` not drawn: no `wrist_cameras.{name}.T_flange_camera` "
                             "in the calibration file")
                continue
            if color is None or depth is None or not view.scene.layers.get("point_cloud", True):
                view.scene.wrist_clouds.hide(name)
                self._wrist_t_ns.pop(name, None)
                if depth is None and meta.get("depth") == "depth_fs":
                    notes.append(f"`{name}` no stereo depth: it runs while the rig is idle "
                                 "and in runs whose policy asks for it")
                elif color is None or depth is None:
                    notes.append(f"`{name}` waiting for image and depth frames")
                continue
            if self._wrist_t_ns.get(name) == depth[1]:
                continue
            q = self._q_at(meta["side"], depth[1])
            if q is None:
                view.scene.wrist_clouds.hide(name)
                notes.append(f"`{name}` not drawn: no {meta['side']} arm joint reading at the frame's time")
                continue
            self._wrist_t_ns[name] = depth[1]
            try:
                points, colors = wrist_cloud.back_project(
                    reshape_stream_frame(color[0], color[2]),
                    reshape_stream_frame(depth[0], depth[2]),
                    entry["hfov_deg"] or meta["hfov_deg"],
                    principal_point=entry.get("principal_point"),
                )
            except (TypeError, ValueError) as exc:
                view.scene.wrist_clouds.hide(name)
                notes.append(f"`{name}` unusable frame: {exc}")
                continue
            view.scene.wrist_clouds.update(name, meta["side"], entry["T_flange_camera"], points, colors, q=q[:7])
            notes.append(f"`{name}` {len(points):,} points")
        if notes:
            view.wrist_cloud_status = " · ".join(notes)

    def _q_at(self, side: str, t_ns: int):
        """``side``'s measured joints at ``t_ns`` (a camera frame's capture time), or None."""
        reader = (getattr(self, "_readers", None) or {}).get(f"{side}/q")
        if reader is None:
            return None
        rate = reader.entry.rate_hz if reader.entry.rate_hz and reader.entry.rate_hz > 0 else 500.0
        lag_s = max(0.0, (time.monotonic_ns() - t_ns) * 1e-9)
        k = int(min(reader.capacity, np.ceil(lag_s * rate * 1.5) + 16))
        try:
            samples = reader.last(k)
        except Exception:  # noqa: BLE001 - producer may be exiting
            return None
        return wrist_cloud.q_at(samples, int(t_ns))

    def _follow_workspace(self, view, state) -> None:
        # Older daemons do not publish a path. Use the rig config for those and standalone viewing.
        path = (state or {}).get("workspace_file", self.scene_geometry_file) or ""
        try:
            version = revision(os.stat(path))
        except OSError:
            version = None
        view.follow_geometry(path)
        if (path, version) == self._geometry_revision:
            return
        self._geometry_revision = path, version
        self._wrist_extrinsics = wrist_cloud.Extrinsics(path)
        self._wrist_t_ns.clear()
        if self._scene_cloud_enabled:
            self._cloud_t_ns = None
            try:
                self.scene_cloud = load_calibration(path, _camera_views(self.scene_camera_views))
                self.scene_cloud_note = f"calibration `{path}`"
            except (ValueError, OSError) as exc:
                self.scene_cloud = None
                self.scene_cloud_note = str(exc)
                view.scene.update_scene_cloud(None, None)
            view.scene_cloud_status = self.scene_cloud_note

    def _render_scene_cloud(self, view, newest) -> None:
        """Draw the calibrated stereo camera's depth stream as a world-frame cloud."""
        calibration = getattr(self, "scene_cloud", None)
        if calibration is None:
            return
        left = newest.get(calibration.left_stream)
        depth = newest.get(calibration.depth_stream)
        if left is None or depth is None:
            self._cloud_t_ns = None
            view.scene.update_scene_cloud(None, None)
            missing = "camera frames" if left is None else f"`{calibration.depth_stream}`"
            view.scene_cloud_status = f"waiting for {missing} · {self.scene_cloud_note}"
            return
        if depth[1] == self._cloud_t_ns:
            return
        self._cloud_t_ns = depth[1]
        try:
            points, colors = back_project(
                calibration,
                reshape_stream_frame(left[0], left[2]).astype(np.uint8, copy=False),
                reshape_stream_frame(depth[0], depth[2]),
            )
        except (TypeError, ValueError) as exc:
            view.scene.update_scene_cloud(None, None)
            view.scene_cloud_status = f"unusable depth frame: {exc}"
            return
        view.scene.update_scene_cloud(points, colors)
        view.scene_cloud_status = f"{len(points):,} points · {self.scene_cloud_note}"

    def _render_depth(self, view, newest) -> None:
        for name, cam in self.cameras.items():
            rgb = newest.get(f"cam/{name}/left")
            depth = newest.get(f"cam/{name}/depth")
            if rgb is None or depth is None:
                continue
            try:
                image = reshape_stream_frame(rgb[0], rgb[2]).astype(
                    np.uint8, copy=False
                )
                z_image = reshape_stream_frame(depth[0], depth[2]).astype(
                    np.float32, copy=False
                )
                if (
                    image.ndim != 3 or image.shape[-1] != 3
                    or z_image.ndim != 2 or image.shape[:2] != z_image.shape
                ):
                    raise ValueError(
                        f"incompatible RGB-D shapes {image.shape} and {z_image.shape}"
                    )
            except (TypeError, ValueError):
                continue
            height, width = z_image.shape
            stride = 4
            z = z_image[::stride, ::stride]
            colors = image[::stride, ::stride]
            vs, us = np.mgrid[0:height:stride, 0:width:stride]
            valid = np.isfinite(z) & (z > 0.2) & (z <= 5.0)
            if not valid.any():
                continue
            fx = (width / 2.0) / np.tan(np.deg2rad(float(cam.hfov_deg)) / 2.0)
            cx, cy = width / 2.0, height / 2.0
            zv = z[valid]
            points = np.stack(
                ((us[valid] - cx) * zv / fx, (vs[valid] - cy) * zv / fx, zv), axis=1
            ).astype(np.float32)
            rotation, translation = geometry.camera_world_pose(cam)
            view.scene.update_depth(points @ rotation.T + translation, colors[valid])
            return
        view.scene.update_depth(None, None)

    @staticmethod
    def _latest_timestamp_group(reader: StreamReader) -> np.ndarray:
        samples = reader.last(reader.capacity)
        if samples.n == 0:
            return np.empty((0, reader.dim))
        return np.asarray(samples.data[samples.t_ns == samples.t_ns[-1]]).copy()

    def _drain_commands(self, view) -> None:
        while True:
            try:
                command = self.command_queue.get_nowait()
            except queue.Empty:
                return
            view.apply_command(command)

    def _newest_live_run(self) -> tuple[str, dict[str, RegistryEntry]] | None:
        root = Path(self.runtime_dir)
        if not root.is_dir():
            return None
        try:
            run_dirs = sorted(
                (path for path in root.iterdir() if (path / "streams").is_dir()),
                key=lambda path: (path / "streams").stat().st_mtime_ns,
                reverse=True,
            )
        except OSError:
            return None
        for run_dir in run_dirs:
            entries = StreamRegistry(root, run_dir.name).discover()
            live = {
                name: entries[name] for name in self.stream_names
                if name in entries
                and schema.entry_matches(self.routes[name], entries[name])
                and (
                    self._entry_pid_is_live(entries[name])
                    if self.routes[name].kind == "horizon"
                    else self._entry_is_live(entries[name])
                )
            }
            if live:
                return run_dir.name, live
        return None

    @staticmethod
    def _entry_pid_is_live(entry: RegistryEntry) -> bool:
        try:
            os.kill(entry.pid, 0)
            return True
        except PermissionError:
            return True
        except ProcessLookupError:
            return False

    @staticmethod
    def _entry_is_live(entry: RegistryEntry) -> bool:
        if not ViserConsumer._entry_pid_is_live(entry):
            return False
        reader = None
        try:
            reader = StreamReader.attach(entry)
            sample = reader.latest()
        except Exception:  # noqa: BLE001
            return False
        finally:
            if reader is not None:
                reader.close()
        if sample.n == 0:
            return True
        rate = entry.rate_hz if entry.rate_hz and entry.rate_hz > 0 else None
        stale_after = max(MIN_STALE_AFTER_S, STALE_PERIODS / rate if rate else MIN_STALE_AFTER_S)
        return time.monotonic_ns() - sample.newest_t_ns <= int(stale_after * 1e9)

    @staticmethod
    def _sync_readers(readers, entries, newest, last_seq) -> None:
        for name in list(readers):
            entry = entries.get(name)
            if entry is None or readers[name].entry.shm_name != entry.shm_name:
                readers.pop(name).close()
                newest.pop(name, None)
                last_seq.pop(name, None)
        for name, entry in entries.items():
            if name not in readers:
                try:
                    readers[name] = StreamReader.attach(entry)
                except Exception:  # noqa: BLE001 - independent streams retry later
                    pass

    @staticmethod
    def _close_readers(readers) -> None:
        for reader in readers.values():
            try:
                reader.close()
            except Exception:  # noqa: BLE001
                pass


@dataclass
class ViserConsumerHandle:
    process: object
    stop_event: object
    command_queue: object
    key: tuple

    def send(self, command: dict) -> None:
        try:
            self.command_queue.put_nowait(command)
        except queue.Full:
            log.warning(
                "dropping viewer command because its queue is full: %s",
                command.get("kind"),
            )

    def stop(self) -> None:
        self.stop_event.set()
        self.process.join(timeout=5.0)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=2.0)
        if self.process.is_alive():
            self.process.kill()
            self.process.join(timeout=2.0)


_LOCK = threading.Lock()
_HANDLE: ViserConsumerHandle | None = None


def _camera_views(views: dict) -> dict:
    """``{camera: [views]}`` in the shape ``scene_depth.load_calibration`` reads (``cam.views``)."""
    from types import SimpleNamespace

    return {name: SimpleNamespace(views=list(v)) for name, v in views.items()}


def start_consumer(
    runtime_dir: str,
    stream_names: list[str],
    host: str,
    port: int,
    rate_hz: float = DEFAULT_VIEWER_RATE_HZ,
    *,
    cameras: dict | None = None,
    factr_urdfs: dict | None = None,
    factr_max_age_s: float = FACTR_MAX_AGE_S,
    scene_cloud=None,
    scene_cloud_note: str = "",
    scene_geometry_file: str = "",
    wrist_cameras: dict | None = None,
    scene_camera_views: dict | None = None,
) -> ViserConsumerHandle:
    """Start or reuse the singleton isolated Viser consumer/server process."""
    global _HANDLE
    with _LOCK:
        runtime_dir = os.path.abspath(runtime_dir)
        key = (runtime_dir, tuple(stream_names), host, int(port), float(rate_hz),
               scene_geometry_file)
        if _HANDLE is not None and _HANDLE.process.is_alive():
            if _HANDLE.key == key:
                return _HANDLE
            _HANDLE.stop()
        ctx = mp.get_context("spawn")
        stop_event, ready_event = ctx.Event(), ctx.Event()
        command_queue, startup_queue = ctx.Queue(maxsize=128), ctx.Queue(maxsize=1)
        node = ViserConsumer(
            runtime_dir, stream_names, host, port, command_queue,
            ready_event, startup_queue, rate_hz=rate_hz,
            cameras=cameras, factr_urdfs=factr_urdfs,
            factr_max_age_s=factr_max_age_s,
            scene_cloud=scene_cloud, scene_cloud_note=scene_cloud_note,
            scene_geometry_file=scene_geometry_file, wrist_cameras=wrist_cameras,
            scene_camera_views=scene_camera_views,
        )
        process = ctx.Process(target=_run_isolated, args=(node, stop_event), name=node.name)
        process.daemon = True
        process.start()
        handle = ViserConsumerHandle(process, stop_event, command_queue, key)
        if not ready_event.wait(STARTUP_TIMEOUT_S):
            handle.stop()
            raise RuntimeError(f"Viser consumer did not bind {host}:{port}")
        try:
            error = startup_queue.get(timeout=0.1)
        except queue.Empty:
            error = None
        if error is not None:
            handle.stop()
            raise RuntimeError(f"Viser consumer failed to start: {error}")
        if not process.is_alive():
            raise RuntimeError("Viser consumer exited during startup")
        _HANDLE = handle
        return handle


def stop_consumer() -> None:
    global _HANDLE
    with _LOCK:
        if _HANDLE is not None:
            _HANDLE.stop()
            _HANDLE = None


atexit.register(stop_consumer)

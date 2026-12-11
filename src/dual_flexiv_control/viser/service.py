"""Dashboard-agnostic facade around the Viser stream-consumer process."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path

import yaml

from ..session import compose_config
from ..visualization import schema
from .client import VISER_VIEW_REVISION
from .consumer import DEFAULT_VIEWER_RATE_HZ
from .consumer import ViserConsumerHandle
from . import wrist_cloud
from .consumer import start_consumer
from .layers import LAYERS
from .layers import WRENCH_STREAM
from .layers import defaults as layer_defaults
from .consumer import stop_consumer
from ..scene_depth import configured_calibration, scene_calibration_file

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 9090


def endpoint_from_env() -> tuple[str, int]:
    return (
        os.environ.get("DFC_VISER_HOST", DEFAULT_HOST),
        int(os.environ.get(
            "DFC_VISER_PORT",
            os.environ.get("DFC_DASHBOARD_WEB_PORT", DEFAULT_PORT),
        )),
    )


def _viewer_metadata():
    rig = os.environ.get("DFC_DASHBOARD_RIG", "").strip()
    cfg = compose_config([f"rig={rig}"] if rig else [])
    cameras = {
        name: cam for name, cam in cfg.cameras.items()
        if "left" in cam.views and "depth" in cam.views
    }
    factr_urdfs = {}
    try:
        workdir = Path(str(cfg.factr.launch.workdir)).expanduser().resolve()
        package = workdir / "src" / "factr_teleop" / "factr_teleop"
        for side in cfg.factr.servers:
            config_path = package / "configs" / f"factr_rizon_{side}.yaml"
            leader = cfg.factr.leaders.get(side)
            name = getattr(leader, "leader_urdf", None)
            if not isinstance(name, str) or not name.strip():
                payload = yaml.safe_load(config_path.read_text()) or {}
                name = payload.get("arm_teleop", {}).get("leader_urdf")
            path = (package / "urdf" / str(name)).resolve()
            if name and path.is_file():
                factr_urdfs[side] = path
    except Exception:
        # The follower-shaped fallback remains useful when the external FACTR
        # checkout is absent (sim/test machines).
        pass
    return cfg, cameras, factr_urdfs


@dataclass
class ViserService:
    host: str
    port: int
    runtime_dir: str
    stream_names: list[str]
    consumer: ViserConsumerHandle
    viewer_rate_hz: float = DEFAULT_VIEWER_RATE_HZ
    view_revision: int = VISER_VIEW_REVISION
    # What the viewer is drawing, kept here so a reloaded page shows the same switches.
    layers: dict = field(default_factory=layer_defaults)

    @property
    def web_url(self) -> str:
        public = os.environ.get("DFC_VISER_PUBLIC_URL")
        return public.rstrip("/") if public else f"http://127.0.0.1:{self.port}"

    def web_url_for_host(self, hostname: str | None) -> str:
        public = os.environ.get("DFC_VISER_PUBLIC_URL")
        return public.rstrip("/") if public else f"http://{hostname or '127.0.0.1'}:{self.port}"

    def send(self, command: dict) -> None:
        self.consumer.send(command)

    def log_event(self, message: str) -> None:
        self.send({"kind": "event", "message": message})

    def show_calibration_target(self, side: str, q) -> None:
        self.send({"kind": "show_calibration", "side": side, "q": list(q)})

    def set_layer(self, name: str, visible: bool) -> None:
        """Show or hide one layer of the 3D view, for everyone looking at it."""
        if name not in LAYERS:
            raise ValueError(f"unknown viewer layer {name!r}")
        self.layers[name] = bool(visible)
        self.send({"kind": "layers", "show": {name: bool(visible)}})

    def clear_calibration_targets(self) -> None:
        self.send({"kind": "clear_calibration"})


_LOCK = threading.Lock()
_SERVICE: ViserService | None = None


def start_service(
    runtime_dir: str | None = None,
    viewer_rate_hz: float = DEFAULT_VIEWER_RATE_HZ,
    host: str | None = None,
    port: int | None = None,
) -> ViserService:
    global _SERVICE
    with _LOCK:
        if _SERVICE is not None and _SERVICE.consumer.process.is_alive():
            return _SERVICE
        cfg, cameras, factr_urdfs = _viewer_metadata()
        runtime_dir = os.path.abspath(
            runtime_dir or os.environ.get("DFC_RUNTIME_DIR") or cfg.runtime.runtime_dir
        )
        stream_names = schema.scene_stream_names(camera_names=tuple(cameras))
        # The session publishes the calibrated camera's depth (its `depth` entry
        # in the rig config); the viewer only reads it and draws the points.
        scene_cloud, scene_cloud_note = configured_calibration(
            cfg.depth, runtime_dir, cfg.cameras
        )
        if scene_cloud is not None:
            stream_names = [
                *stream_names, scene_cloud.left_stream, scene_cloud.depth_stream,
            ]
        # Wrist RGB-D cameras: their colour and depth streams, drawn on the arm.
        wrist = wrist_cloud.wrist_cameras(cfg.cameras, cfg.depth)
        stream_names = [*stream_names, *wrist_cloud.stream_names(wrist)]
        # External TCP wrench in each arm's base frame, drawn as arrows at the
        # TCP. Listed here, not in the scene schema, so it is not also recorded.
        stream_names = [*stream_names, *(f"{side}/{WRENCH_STREAM}" for side in schema.SIDES)]
        env_host, env_port = endpoint_from_env()
        host, port = host or env_host, int(port or env_port)
        consumer = start_consumer(
            runtime_dir, stream_names, host, port, viewer_rate_hz,
            cameras=cameras, factr_urdfs=factr_urdfs,
            factr_max_age_s=float(cfg.factr.max_age_s),
            scene_cloud=scene_cloud, scene_cloud_note=scene_cloud_note,
            scene_geometry_file=str(scene_calibration_file(cfg.depth, runtime_dir) or ""), wrist_cameras=wrist,
            scene_camera_views={name: list(cam.views) for name, cam in cfg.cameras.items()},
        )
        _SERVICE = ViserService(
            host, port, runtime_dir, stream_names, consumer, viewer_rate_hz
        )
        return _SERVICE


def get_service() -> ViserService:
    if _SERVICE is None:
        raise RuntimeError("Viser service has not been started")
    return _SERVICE


def service_if_started() -> ViserService | None:
    return _SERVICE


def stop_service() -> None:
    global _SERVICE
    with _LOCK:
        stop_consumer()
        _SERVICE = None


def restart_service() -> ViserService:
    stop_service()
    return start_service()


def main() -> None:
    service = start_service()
    print(f"Viser stream service: {service.web_url}")
    try:
        while True:
            if not service.consumer.process.is_alive():
                raise RuntimeError("Viser consumer exited")
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        stop_service()

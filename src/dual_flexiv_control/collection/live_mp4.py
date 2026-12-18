"""Enable live reads of LeRobot's actual MP4 during an agent evaluation."""

from functools import partial
from types import FunctionType, SimpleNamespace


def _with_globals(fn, **overrides):
    private = FunctionType(fn.__code__, {**fn.__globals__, **overrides},
                           fn.__name__, fn.__defaults__, fn.__closure__)
    private.__kwdefaults__ = fn.__kwdefaults__
    return private


def enable_live_mp4(dataset) -> object | None:
    """Enable hybrid MP4 before the first frame, or keep the original writer.

    LeRobot starts one encoder thread per camera. It exposes codec settings
    but no container options. Give only this writer's thread factory a private
    PyAV binding. Bound automatic SVT-AV1 parallelism for this writer only.
    """
    encoder = getattr(getattr(dataset, "writer", None), "_streaming_encoder", None)
    if (getattr(encoder, "_episode_active", True)
            or not isinstance(getattr(encoder, "_video_paths", None), dict)
            or not isinstance(getattr(encoder, "_dropped_frames", None), dict)):
        return None
    start = getattr(getattr(encoder, "start_episode", None), "__func__", None)
    if not isinstance(start, FunctionType) or "_CameraEncoderThread" not in start.__code__.co_names:
        return None
    if getattr(start, "_dfc_live_mp4", False):
        return encoder
    thread = start.__globals__.get("_CameraEncoderThread")
    run = getattr(thread, "run", None)
    if not isinstance(thread, type) or not isinstance(run, FunctionType):
        return None
    av = run.__globals__.get("av")
    if not {"av", "open"}.issubset(run.__code__.co_names):
        return None
    try:
        options = av.ContainerFormat("mp4", "w").options
        flags = {c.name for o in options if o.name == "movflags" for c in o.choices}
        # Flush a fragment at keyframes. On close FFmpeg rewrites the index
        # in place and the same file becomes a conventional seekable MP4.
        # Negative CTS offsets keep frame zero at time zero for reordered codecs.
        required = ("frag_keyframe", "empty_moov", "default_base_moof",
                    "hybrid_fragmented", "negative_cts_offsets")
        if not flags.issuperset(required):
            return None
        local_av = SimpleNamespace(**vars(av))
        local_av.open = partial(av.open, container_options={
            "movflags": "+".join(required), "flush_packets": "1",
        })
        live_thread = type("LiveCameraEncoder", (thread,), {"run": _with_globals(run, av=local_av)})
        local_start = _with_globals(start, _CameraEncoderThread=live_thread)
        local_start._dfc_live_mp4 = True
        # PyAV opens each codec on the first image while holding the GIL.
        # Four auto-sized SVT pools can stall dispatch for hundreds of ms.
        # LeRobot maps this budget to SVT's lp option per camera.
        if (getattr(encoder, "vcodec", None) == "libsvtav1"
                and getattr(encoder, "encoder_threads", False) is None):
            encoder.encoder_threads = 1
        encoder.start_episode = local_start.__get__(encoder)
    except (AttributeError, TypeError, ValueError):
        # Older LeRobot/PyAV versions still record normally.
        return None
    return encoder

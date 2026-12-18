"""Typed CPU-array results; clients never require model dependencies."""

from dataclasses import dataclass

import numpy as np

from .transport import Endpoint, ToolError


def rgb_image(image, name="image") -> np.ndarray:
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) == 0:
        raise ToolError(f"{name} must be a nonempty uint8 RGB array with shape (H, W, 3)")
    return np.ascontiguousarray(image)


def segmentation_inputs(image, prompt, threshold):
    image = rgb_image(image)
    if not isinstance(prompt, str) or not prompt.strip():
        raise ToolError("SAM3 prompt must be a nonempty string")
    threshold = float(threshold)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ToolError("SAM3 threshold must be between 0 and 1")
    return image, prompt, threshold


def stereo_inputs(left, right):
    left, right = rgb_image(left, "left"), rgb_image(right, "right")
    if left.shape != right.shape:
        raise ToolError("rectified stereo images must have identical shapes")
    return left, right


@dataclass(frozen=True)
class SegmentationResult:
    masks: np.ndarray  # bool (N, H, W), aligned to the input image
    boxes: np.ndarray  # float32 (N, 4), xyxy in input-image pixels
    scores: np.ndarray  # float32 (N,)


@dataclass(frozen=True)
class StereoResult:
    disparity: np.ndarray  # float32 (H, W), pixels, aligned to the left image
    valid: np.ndarray  # bool (H, W), finite positive disparity and right correspondence in view
    depth_m: np.ndarray | None  # float32 (H, W), NaN for invalid pixels; None without calibration


class SAM3:
    """Call with an RGB image and text, or use segment_point, segment_box or track."""

    def __init__(self, url: str = "", *, timeout_s: float = 60.0):
        self._endpoint = Endpoint(url, "sam3", timeout_s)

    def __call__(self, image, prompt: str, *, threshold: float = 0.5) -> SegmentationResult:
        image, prompt, threshold = segmentation_inputs(image, prompt, threshold)
        result = self._endpoint.infer({"image": image}, prompt=prompt, threshold=threshold)
        return self._result(image, result)

    def segment_point(self, image, pixel_x, pixel_y):
        """Return SegmentationResult candidates best first for a foreground pixel (column, row)."""
        image = rgb_image(image)
        return self._result(image, self._endpoint.infer(
            {"image": image}, op="point", point=[float(pixel_x), float(pixel_y)]))

    def segment_box(self, image, box, *, point=None):
        """Segment an xyxy pixel box with an optional foreground (x,y). Returns SegmentationResult."""
        image = rgb_image(image)
        return self._result(image, self._endpoint.infer(
            {"image": image}, op="box", box=list(map(float, box)),
            point=None if point is None else list(map(float, point))))

    def tracker_init(self, image, prompt=None, *, box=None, point=None, threshold=0.5):
        """Seed one object by text, xyxy box or pixel pair. Returns (tracker_id, SegmentationResult)."""
        image = rgb_image(image)
        result = self._endpoint.infer({"image": image}, op="init", prompt=prompt,
                                      box=None if box is None else list(map(float, box)),
                                      point=None if point is None else list(map(float, point)),
                                      threshold=float(threshold))
        return str(result["tracker_id"].item()), self._result(image, result)

    def tracker_update(self, tracker_id, image):
        """Advance a session with the next RGB frame. Empty masks indicate a lost object."""
        image = rgb_image(image)
        return self._result(image, self._endpoint.infer({"image": image}, op="update", tracker_id=tracker_id))

    def tracker_close(self, tracker_id):
        """Free a tracker. Safe to repeat."""
        self._endpoint.infer({}, op="close", tracker_id=tracker_id)

    def track(self, frames, prompt=None, *, box=None, point=None, threshold=0.5):
        """Track one object over a finite RGB iterable. Return the last SegmentationResult and close."""
        frames = iter(frames)
        first = next(frames, None)
        if first is None:
            raise ValueError("tracking needs at least one RGB frame")
        token, result = self.tracker_init(first, prompt, box=box, point=point, threshold=threshold)
        try:
            for frame in frames:
                result = self.tracker_update(token, frame)
            return result
        finally:
            self.tracker_close(token)

    def _result(self, image, result):
        try:
            masks = result["masks"]
            boxes = np.asarray(result["boxes"], dtype=np.float32)
            scores = np.asarray(result["scores"], dtype=np.float32)
            n = len(scores)
            if masks.dtype != np.bool_ or masks.shape != (n, *image.shape[:2]):
                raise ValueError("masks must be bool (N, H, W) at input resolution")
            if boxes.shape != (n, 4) or scores.shape != (n,):
                raise ValueError("boxes/scores shapes do not match masks")
            if not np.isfinite(boxes).all() or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
                raise ValueError("nonfinite boxes or invalid scores")
        except (KeyError, TypeError, ValueError) as exc:
            raise ToolError(f"invalid SAM3 result: {exc}") from exc
        return SegmentationResult(masks, boxes, scores)


class FoundationStereo:
    """Disparity for a rectified RGB pair; optional metric depth from calibration.

    ``focal_length_px`` must match this image resolution; ``baseline_m`` is the
    positive stereo baseline. No calibration or rectification is guessed, and the
    result is always at the input resolution.
    """

    _tool = "foundationstereo"

    def __init__(self, url: str = "", *, timeout_s: float = 60.0):
        self._endpoint = Endpoint(url, self._tool, timeout_s)

    def __call__(self, left, right, *, focal_length_px=None, baseline_m=None) -> StereoResult:
        left, right = stereo_inputs(left, right)
        if (focal_length_px is None) != (baseline_m is None):
            raise ToolError("provide both focal_length_px and baseline_m, or neither")
        if focal_length_px is not None:
            focal_length_px, baseline_m = float(focal_length_px), float(baseline_m)
            if not all(np.isfinite(v) and v > 0 for v in (focal_length_px, baseline_m)):
                raise ToolError("focal_length_px and baseline_m must be finite and positive")
        result = self._endpoint.infer({"left": left, "right": right})
        try:
            disparity = np.asarray(result["disparity"], dtype=np.float32)
            if disparity.shape != left.shape[:2]:
                raise ValueError("disparity must have input-image shape (H, W)")
        except (KeyError, TypeError, ValueError) as exc:
            raise ToolError(f"invalid {self._tool} result: {exc}") from exc
        valid = np.isfinite(disparity) & (disparity > 0)
        valid &= np.arange(disparity.shape[1])[None, :] - disparity >= 0
        depth = None
        if focal_length_px is not None:
            depth = np.full(disparity.shape, np.nan, dtype=np.float32)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                np.divide(focal_length_px * baseline_m, disparity, out=depth, where=valid)
            valid &= np.isfinite(depth) & (depth > 0)
            depth[~valid] = np.nan
        return StereoResult(disparity, valid, depth)


class FastFoundationStereo(FoundationStereo):
    """The real-time stereo model: same call and result as ``FoundationStereo``.

    Many times faster and somewhat less exact, most visibly at thin edges. Use it
    where a program looks often (watching while it moves, re-checking a scene)
    and ``FoundationStereo`` where one careful measurement decides a grasp.
    """

    _tool = "foundationstereo_fast"

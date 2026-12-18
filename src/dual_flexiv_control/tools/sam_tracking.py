"""Single-object SAM3 video memory on the same backbone as interactive segmentation."""

import secrets
import time

import numpy as np

from .perception import rgb_image, segmentation_inputs


TRACKER_TTL_S = 120


def _masks(masks, scores):
    masks = np.asarray(masks, dtype=bool)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1).clip(0, 1)
    order = [i for i in np.argsort(-scores) if masks[i].any()]
    boxes = []
    for i in order:
        y, x = np.nonzero(masks[i])
        boxes.append([x.min(), y.min(), x.max() + 1, y.max() + 1])
    return dict(masks=masks[order], boxes=np.asarray(boxes, np.float32).reshape(-1, 4),
                scores=scores[order])


def _interactive(model, state, shape, box, point):
    h, w = shape
    kwargs = {}
    if box is not None:
        x, y, right, bottom = box
        if not (0 <= x < right <= w and 0 <= y < bottom <= h):
            raise ValueError("invalid xyxy box")
        kwargs["box"] = np.asarray(box, np.float32)
    if point is not None:
        x, y = point
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError("invalid foreground pixel")
        kwargs.update(point_coords=np.asarray([point], np.float32), point_labels=np.array([1]))
    if not kwargs:
        raise ValueError("missing SAM3 prompt")
    masks, scores, _ = model.predict_inst(state, multimask_output=True, **kwargs)
    return _masks(masks, scores)


class Sessions:
    """Serialized by ToolServer. Tokens are random, bounded and expire after inactivity."""

    def __init__(self):
        self.active = {}

    def infer(self, processor, torch, arrays, params):
        from PIL import Image
        from torchvision.transforms.v2.functional import to_image

        now = time.monotonic()
        self.active = {k: v for k, v in self.active.items() if now - v[0] < TRACKER_TTL_S}
        op = params.get("op", "text")
        token = params.get("tracker_id")
        if op == "close":
            self.active.pop(token, None)
            return {}
        if op not in ("text", "point", "box", "init", "update"):
            raise ValueError("unknown SAM3 operation")
        image = rgb_image(arrays["image"])
        h, w = image.shape[:2]
        if op == "init" and len(self.active) >= 4:
            raise ValueError("close an existing SAM3 tracker first")
        if op == "update":
            if token not in self.active:
                raise ValueError("unknown or expired SAM3 tracker")
            _, video = self.active[token]
            if (h, w) != (video["video_height"], video["video_width"]):
                raise ValueError("tracker frame dimensions changed")
        pil = Image.fromarray(image)
        state = processor.set_image(pil)
        model = processor.model
        if op != "update":
            prompt = params.get("prompt")
            if op == "text" or (op == "init" and prompt is not None):
                if params.get("box") is not None or params.get("point") is not None:
                    raise ValueError("use text or spatial prompts separately")
                _, prompt, threshold = segmentation_inputs(image, prompt, params.get("threshold", .5))
                processor.set_confidence_threshold(threshold)
                out = processor.set_text_prompt(state=state, prompt=prompt)
                scores = out["scores"].detach().float().cpu().numpy()
                order = np.argsort(-scores) if op == "init" else slice(None)
                result = dict(masks=out["masks"][:, 0].detach().cpu().numpy().astype(bool)[order],
                              boxes=out["boxes"].detach().float().cpu().numpy()[order], scores=scores[order])
            else:
                result = _interactive(model, state, (h, w), params.get("box"), params.get("point"))
            if op != "init":
                return result
            if not len(result["masks"]) or not result["masks"][0].any():
                raise ValueError("no instance for tracker initialization")
        tracker = model.inst_interactive_predictor.model
        # Sam3Processor has already run the shared backbone and feature projections.
        tensor = processor.transform(to_image(pil).to(processor.device)).unsqueeze(0)
        features = tensor, state["backbone_out"]["sam2_backbone_out"]
        if op == "init":
            token = secrets.token_hex(16)
            video = tracker.init_state(video_height=h, video_width=w, num_frames=1,
                                       cached_features={0: features})
            tracker.add_new_mask(video, 0, 1, torch.as_tensor(result["masks"][0].copy()))
            tracker.propagate_in_video_preflight(video)
            result = {k: v[:1] for k, v in result.items()}
            result["tracker_id"] = np.asarray(token)
        else:
            # Discard partially advanced state on inference errors.
            self.active.pop(token)
            i = video["num_frames"]
            video["num_frames"] += 1
            video["cached_features"] = {i: features}
            frame, _, _, masks, logits = next(tracker.propagate_in_video(
                video, i, 0, False, tqdm_disable=True))
            if frame != i:
                raise ValueError("SAM3 returned the wrong frame")
            result = _masks((masks[:, 0] > 0).cpu().numpy(), logits.float().sigmoid().cpu().numpy())
            # Preserve the conditioning frame and a sliding window of recent memory.
            video["frames_already_tracked"].pop(i - 32, None)
            for outputs in [video["output_dict"], *video["output_dict_per_obj"].values()]:
                outputs["non_cond_frame_outputs"].pop(i - 32, None)
        video["cached_features"].clear()
        self.active[token] = time.monotonic(), video
        return result

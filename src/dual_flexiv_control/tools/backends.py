"""Model adapters loaded only by the standalone tool server.

Install each model's upstream environment on the inference host. Keep those
dependencies out of the robot/dashboard environment.
"""

from pathlib import Path
import sys

from .perception import segmentation_inputs, stereo_inputs


class SAM3Backend:
    def __init__(self, checkpoint: str, *, device: str = "cuda"):
        import torch
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
        self.torch = torch
        self.device = device
        # Explicit checkpoint avoids an unexpected model download at service start.
        model = build_sam3_image_model(
            checkpoint_path=str(checkpoint), load_from_HF=False, device="cpu",
        ).to(device).eval()
        self.processor = Sam3Processor(model, device=device)

    def __call__(self, arrays: dict, parameters: dict) -> dict:
        from PIL import Image

        image, prompt, threshold = segmentation_inputs(
            arrays["image"], parameters["prompt"], parameters.get("threshold", 0.5)
        )
        torch = self.torch
        # Upstream's image encoder computes in bfloat16 and relies on autocast
        # to keep the layers around it in step, as its own predictors do.
        autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda"))
        with torch.inference_mode(), autocast:
            self.processor.set_confidence_threshold(threshold)
            # PIL preserves H/W semantics in SAM3's image processor.
            state = self.processor.set_image(Image.fromarray(image))
            result = self.processor.set_text_prompt(state=state, prompt=prompt)
            return {
                "masks": result["masks"][:, 0].detach().cpu().numpy().astype(bool),
                "boxes": result["boxes"].detach().float().cpu().numpy(),
                "scores": result["scores"].detach().float().cpu().numpy(),
            }


class FoundationStereoBackend:
    def __init__(self, checkpoint: str, *, repo: str, device: str = "cuda", iters: int = 32):
        import torch
        from omegaconf import OmegaConf

        if not device.startswith("cuda"):
            raise ValueError("FoundationStereo service requires a CUDA device")
        if iters <= 0:
            raise ValueError("FoundationStereo iters must be positive")
        repo_path = Path(repo).expanduser().resolve(strict=True)
        if not (repo_path / "core" / "foundation_stereo.py").is_file():
            raise ValueError("--repo must point to the upstream FoundationStereo checkout")
        # Upstream uses absolute imports from 'core'. This service runs in its
        # own process/environment, with one FoundationStereo checkout.
        sys.path.insert(0, str(repo_path))
        from core.foundation_stereo import FoundationStereo
        from core.utils.utils import InputPadder

        checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
        config = OmegaConf.load(checkpoint.with_name("cfg.yaml"))
        if "vit_size" not in config:
            config.vit_size = "vitl"
        config.valid_iters = iters
        model = FoundationStereo(config)
        weights = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
        model.load_state_dict(weights["model"])
        self.model = model.to(device).eval()
        self.torch = torch
        self.device = device
        self.padder_type = InputPadder
        self.iters = iters

    def __call__(self, arrays: dict, parameters: dict) -> dict:
        left, right = stereo_inputs(arrays["left"], arrays["right"])
        torch = self.torch
        with torch.inference_mode(), torch.cuda.device(self.device), torch.autocast("cuda", dtype=torch.float16):
            images = [
                torch.from_numpy(image.copy()).to(self.device).float().permute(2, 0, 1)[None]
                for image in (left, right)
            ]
            padder = self.padder_type(images[0].shape, divis_by=32, force_square=False)
            image_left, image_right = padder.pad(*images)
            disparity = self.model.forward(image_left, image_right, iters=self.iters, test_mode=True)
            disparity = padder.unpad(disparity.float())[0, 0].detach().cpu().numpy()
        return {"disparity": disparity}


class FastFoundationStereoBackend:
    """Fast-FoundationStereo, the real-time model, behind the same stereo call.

    ``scale`` shrinks the pair before matching and the disparity is returned at
    the input size, in input pixels. Disparities above ``max_disp`` (counted in
    the shrunk image) cannot be represented and come back too small, so keep the
    nearest surface comfortably under it.
    """

    def __init__(self, checkpoint: str, *, repo: str, device: str = "cuda", iters: int = 8,
                 max_disp: int | None = None, scale: float = 1.0):
        import cv2
        import torch

        if not device.startswith("cuda"):
            raise ValueError("Fast-FoundationStereo service requires a CUDA device")
        if iters <= 0:
            raise ValueError("Fast-FoundationStereo iters must be positive")
        if not 0 < scale <= 1:
            raise ValueError("Fast-FoundationStereo scale must be in (0, 1]")
        repo_path = Path(repo).expanduser().resolve(strict=True)
        if not (repo_path / "core" / "distill_block.py").is_file():
            raise ValueError("--repo must point to the upstream Fast-FoundationStereo checkout")
        # The checkpoint pickles classes from upstream's top-level 'core' package.
        sys.path.insert(0, str(repo_path))
        from core.utils.utils import InputPadder

        checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
        # Upstream publishes the whole model as a pickle, not a state dict, so
        # loading it runs code from the file: serve only NVIDIA's own checkpoints.
        model = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
        if max_disp is None:
            max_disp = int(model.args.max_disp)
        if max_disp < 16:
            raise ValueError("Fast-FoundationStereo max_disp must be at least 16")
        model.args.valid_iters = iters
        model.args.max_disp = max_disp
        if "normalize" not in model.args:
            # Published checkpoints predate this flag; upstream's own export
            # script reads a missing one as True.
            model.args.normalize = True
        self.model = model.to(device).eval()
        self.cv2 = cv2
        self.torch = torch
        self.device = device
        self.padder_type = InputPadder
        self.iters = iters
        self.scale = float(scale)

    def __call__(self, arrays: dict, parameters: dict) -> dict:
        left, right = stereo_inputs(arrays["left"], arrays["right"])
        height, width = left.shape[:2]
        size = (max(32, round(width * self.scale)), max(32, round(height * self.scale)))
        if size != (width, height):
            left, right = (
                self.cv2.resize(image, size, interpolation=self.cv2.INTER_AREA) for image in (left, right)
            )
        torch = self.torch
        with torch.inference_mode(), torch.cuda.device(self.device), torch.autocast("cuda", dtype=torch.float16):
            images = [
                torch.from_numpy(image.copy()).to(self.device).float().permute(2, 0, 1)[None]
                for image in (left, right)
            ]
            padder = self.padder_type(images[0].shape, divis_by=32, force_square=False)
            image_left, image_right = padder.pad(*images)
            disparity = self.model.forward(
                image_left, image_right, iters=self.iters, test_mode=True,
                optimize_build_volume="pytorch1",
            )
            disparity = padder.unpad(disparity.float())[0, 0].clamp_min(0).detach().cpu().numpy()
        if size != (width, height):
            # Nearest keeps depth edges sharp; blending would invent surfaces
            # between an object and what is behind it.
            disparity = self.cv2.resize(disparity, (width, height), interpolation=self.cv2.INTER_NEAREST)
            disparity = disparity * (width / size[0])
        return {"disparity": disparity.astype("float32")}

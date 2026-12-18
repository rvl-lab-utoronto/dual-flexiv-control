"""Molmo image questions and pointing via a host-selected local model server."""

import base64
from io import BytesIO
import json
import re
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .perception import rgb_image
from .transport import Endpoint, ToolError


def _pixel(text, w, h):
    # Molmo2 uses an image index then object-id/x/y triples. Molmo uses percentages.
    match = re.search(r"""<points\s+coords=["']([^"']+)["']""", text, re.I)
    if match:
        values = match[1].split()
        if len(values) < 4 or (len(values) - 1) % 3:
            raise ToolError("malformed Molmo2 coordinates")
        x, y = map(float, values[2:4])
        scale = 1000
    else:
        match = re.search(r"""<points?\s+x\d*=["']([\d.]+)["']\s+y\d*=["']([\d.]+)["']""", text, re.I)
        if not match:
            return None
        x, y = map(float, match.groups())
        scale = 100
    if not 0 <= x <= scale or not 0 <= y <= scale:
        raise ToolError("Molmo returned out-of-range coordinates")
    return min(w - 1, int(w * x / scale)), min(h - 1, int(h * y / scale))


class Molmo:
    """Visual queries to a configured Molmo service. No credentials or URLs in policies."""

    def __init__(self, url="", *, timeout_s=60):
        self._endpoint = Endpoint(url, "molmo", timeout_s)

    def query(self, prompt, image=None):
        """Return the model's text response to a question with optional uint8 RGB."""
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt.encode()) > 4096:
            raise ValueError("expected a nonempty question up to 4096 bytes")
        arrays = {} if image is None else {"image": rgb_image(image)}
        return str(self._endpoint.infer(arrays, prompt=prompt)["text"].item())

    __call__ = query

    def query_yes_no(self, prompt, image=None):
        """Return bool. Ambiguous or missing answers raise ToolError."""
        reply = self.query(prompt + "\nAnswer only yes or no.", image)
        match = re.fullmatch(r"\s*(yes|no)[.!]?\s*", reply, re.I)
        if not match:
            raise ToolError("Molmo did not answer yes or no")
        return match[1].lower() == "yes"

    def point_prompt(self, image, query):
        """Return the first matching (x,y) pixel, or None if no point was returned."""
        image = rgb_image(image)
        answer = self.query(f"Point to {query}.", image)
        return _pixel(answer, image.shape[1], image.shape[0])


class MolmoBackend:
    def __init__(self, base_url, model):
        if urlsplit(base_url).scheme not in ("http", "https"):
            raise ValueError("supply the local Molmo OpenAI-compatible /v1 base URL")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model

    def __call__(self, arrays, parameters):
        from PIL import Image

        prompt = parameters["prompt"]
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt.encode()) > 4096:
            raise ValueError("invalid Molmo prompt")
        content = []
        if "image" in arrays:
            image = rgb_image(arrays["image"])
            buf = BytesIO()
            Image.fromarray(image).save(buf, format="PNG")
            url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": url}})
        content.append({"type": "text", "text": prompt})
        body = dict(model=self.model, messages=[dict(role="user", content=content)],
                    temperature=0, max_tokens=512)
        req = Request(self.url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=90) as response:
            text = json.loads(response.read(1024 * 1024))["choices"][0]["message"]["content"]
        if not isinstance(text, str) or not text.strip():
            raise ToolError("empty Molmo response")
        return {"text": text}


class LocalMolmoBackend:
    """Local safetensors model, using native Transformers code and no remote downloads."""

    def __init__(self, checkpoint, device):
        from pathlib import Path

        import torch
        from transformers import AutoProcessor, Molmo2ForConditionalGeneration

        path = Path(checkpoint).resolve(strict=True)
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        self.model = Molmo2ForConditionalGeneration.from_pretrained(
            path, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16,
            device_map=device).eval()

    def __call__(self, arrays, parameters):
        from PIL import Image

        prompt = parameters["prompt"]
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt.encode()) > 4096:
            raise ValueError("invalid Molmo prompt")
        content = []
        if "image" in arrays:
            content.append(dict(type="image", image=Image.fromarray(rgb_image(arrays["image"]))))
        content.append(dict(type="text", text=prompt))
        inputs = self.processor.apply_chat_template(
            [dict(role="user", content=content)], tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt").to(self.model.device)
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, do_sample=False, max_new_tokens=128)
        text = self.processor.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        if not text.strip():
            raise ToolError("empty Molmo response")
        return {"text": text.strip()}

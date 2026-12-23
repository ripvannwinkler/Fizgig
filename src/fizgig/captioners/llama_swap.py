"""OpenAI-compatible vision captioner for local llama-swap lanes (e.g. single-GPU models on GPU 0).

Runs entirely over HTTP with stdlib + Pillow so the worker never touches Fizgig's training GPU. Follows Fizgig's
Captions tab instructions and supports multi-frame clips just like Qwen3-VL."""
from __future__ import annotations

import base64
import io
import json
import re
import urllib.error
import urllib.request

from fizgig.captioners import Captioner, CaptionRequest, CaptionResult

_DEFAULT_INSTRUCTION = (
    "Write one factual training caption for this image as a single sentence, describing only what is visible."
)
_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_PREAMBLE_RE = re.compile(
    r"^\s*(?:"
    r"(?:in|within)\s+th(?:is|e)\s+(?:image|photo|photograph|picture|shot)\s*,?\s*|"
    r"th(?:is|e)\s+(?:image|photo|photograph|picture|shot)\s+"
    r"(?:shows?|depicts?|features?|captures?|presents?|displays?|is\s+of)\s+|"
    r"here\s+(?:is|we\s+see)\s+|"
    r"we\s+see\s+|"
    r"the\s+(?:image|photo)\s+is\s+a\s+"
    r")",
    re.IGNORECASE,
)


def _cap_image(im, megapixels: float):
    """Downscale an RGB PIL image so its area is <= megapixels (never upscale)."""
    from PIL import Image

    if im.mode != "RGB":
        im = im.convert("RGB")
    cap = int(megapixels * 1024 * 1024)
    w, h = im.size
    if w * h > cap and w > 0 and h > 0:
        scale = (cap / (w * h)) ** 0.5
        im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    return im


def _image_data_url(im) -> str:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _clean_caption(text: str) -> str:
    """Strip any stray <think> tags, wrapping quotes, and leading 'This image shows…' preambles."""
    cleaned = _THINK_RE.sub("", text or "").strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ('"', "'"):
        cleaned = cleaned[1:-1].strip()
    out = cleaned
    for _ in range(3):
        stripped = _PREAMBLE_RE.sub("", out, count=1)
        if stripped == out:
            break
        out = stripped
    out = " ".join(out.split()).strip()
    return out if out else " ".join(cleaned.split()).strip()


class LlamaSwapCaptioner(Captioner):
    def load(self) -> None:
        self.base_url = str(self.files["base_url"]).rstrip("/")
        self.model = str(self.files["model"])
        self.extra_body = dict(self.files.get("extra_body") or ())
        self.thinking_headroom = int(self.files.get("thinking_headroom") or 0)

        req = urllib.request.Request(f"{self.base_url}/models", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            raise RuntimeError(f"Could not reach llama-swap at {self.base_url}: {exc}") from exc

        models = {m.get("id") for m in (data.get("data") or []) if isinstance(m, dict)}
        if models and self.model not in models:
            raise RuntimeError(f"Model {self.model!r} is not configured in llama-swap at {self.base_url}")

    def caption(self, image, request: CaptionRequest) -> CaptionResult:
        srcs = list(image) if isinstance(image, (list, tuple)) else [image]
        each_mp = 1.0 if len(srcs) == 1 else max(0.25, 1.0 / len(srcs))
        ims = [_cap_image(im, each_mp) for im in srcs]

        instruction = (request.instruction or "").strip() or _DEFAULT_INSTRUCTION
        content = [{"type": "image_url", "image_url": {"url": _image_data_url(im)}} for im in ims]
        content.append({"type": "text", "text": instruction})

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": int(request.max_new_tokens or 120) + self.thinking_headroom,
            "temperature": 0.5,
            "top_p": 0.9,
            "reasoning_effort": "none",
            "enable_thinking": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        payload.update(self.extra_body)

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            # Cold-loading a 20-35 GB basalt pack on GPU 0 can take ~20-60 s on the first image.
            with urllib.request.urlopen(req, timeout=600) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").strip()[:300]
            raise RuntimeError(f"llama-swap HTTP {exc.code}: {detail}") from exc
        except Exception as exc:
            raise RuntimeError(f"llama-swap request failed: {exc}") from exc

        choices = data.get("choices") or []
        msg = (choices[0].get("message") or {}) if choices else {}
        text = msg.get("content") or ""
        return CaptionResult(text=_clean_caption(text))

    def unload(self) -> None:
        # Leave llama-swap's own TTL / group swapper in charge of GPU 0 residency.
        pass

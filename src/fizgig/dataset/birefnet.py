"""High-detail person mattes for Image Prep's Person finder: BiRefNet (MIT, commercial use allowed by the authors)
on ONNX Runtime's CPU, as the outline behind Fizgig's six MediaPipe part classes.

Two pinned checkpoints, both from rembg's releases of the official BiRefNet ONNX exports:
  lite     224 MB - Swin-T backbone, 1024x1024, a good default
  portrait 973 MB - trained on portraits, worth it for close-up sets

Preprocessing and probability stretching follow rembg's BiRefNet session exactly; the picture is mirrored to a
square first (as automask's other models are) so a portrait isn't squashed into the model's square input. The result
is a soft alpha matte at the picture's own size, not a binary mask.
"""
import hashlib
import os
import threading
import time
import urllib.request

import numpy as np
from PIL import Image

VARIANTS = {
    "lite": {"label": "General lite (224 MB)", "mb": 224,
             "file": "BiRefNet-general-lite-epoch232.onnx",
             "url": "https://github.com/danielgatis/rembg/releases/download/v0.0.0/"
                    "BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
             "md5": "4fab47adc4ff364be1713e97b7e66334"},
    "portrait": {"label": "Portrait (973 MB)", "mb": 973,
                 "file": "BiRefNet-portrait-epoch150.onnx",
                 "url": "https://github.com/danielgatis/rembg/releases/download/v0.0.0/"
                        "BiRefNet-portrait-epoch_150.onnx",
                 "md5": "c3a64a6abf20250d090cd055f12a3b67"},
}
DEFAULT = "lite"
_lock = threading.Lock()
_fetch = {}                      # variant -> {"state", "error", "at"}
_MEAN, _STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
_MIN_SUBJECT_PROBABILITY = 0.1    # rembg: below this a map is noise, not a subject; don't stretch it


def available() -> bool:
    """Whether the matte model's runtime (onnxruntime) is installed here."""
    try:
        import onnxruntime  # noqa: F401
        return True
    except Exception:
        return False


def variant(key):
    return VARIANTS.get(str(key or "").lower(), VARIANTS[DEFAULT])


def model_path(models_dir, key=DEFAULT):
    return os.path.join(models_dir, variant(key)["file"])


def find_model(models_dir, key=DEFAULT):
    p = model_path(models_dir, key)
    return p if os.path.isfile(p) else ""


def _md5(path) -> str:
    try:
        h = hashlib.md5(usedforsecurity=False)
    except TypeError:                                     # older Pythons / non-FIPS builds
        h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_model(models_dir, key=DEFAULT, log=print):
    """The pinned ONNX file, downloaded and checked once. Temp + replace: an interrupted download never leaves a
    half-written model that would fail at load time."""
    v = variant(key)
    path = model_path(models_dir, key)
    if os.path.isfile(path) and _md5(path) == v["md5"]:
        return path
    os.makedirs(models_dir, exist_ok=True)
    log(f"Downloading the BiRefNet person matte ({v['label']}, {v['mb']} MB, once) ...\n")
    tmp = path + ".part"
    try:
        urllib.request.urlretrieve(v["url"], tmp)
        if _md5(tmp) != v["md5"]:
            raise RuntimeError("the downloaded person matte isn't the expected file - try again later")
        os.replace(tmp, path)
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return path


def download(models_dir, key=DEFAULT):
    """Fetch a checkpoint on a worker thread; fetch_state() follows it, as for SAM 3.1."""
    key = str(key or DEFAULT).lower()
    with _lock:
        if (_fetch.get(key) or {}).get("state") == "running":
            return
        _fetch[key] = {"state": "running", "error": "", "at": time.time()}

    def work():
        try:
            ensure_model(models_dir, key)
            with _lock:
                _fetch[key] = {"state": "done", "error": "", "at": time.time()}
        except Exception as e:
            with _lock:
                _fetch[key] = {"state": "failed", "error": str(e), "at": time.time()}
    threading.Thread(target=work, daemon=True).start()


def fetch_state(models_dir, key=DEFAULT):
    """{"state", "error", "mb"} for one checkpoint's download (mb is what has arrived so far)."""
    key = str(key or DEFAULT).lower()
    with _lock:
        st = dict(_fetch.get(key) or {"state": "", "error": "", "at": 0.0})
    got = 0.0
    if st["state"] == "running":
        try:
            got = os.path.getsize(model_path(models_dir, key) + ".part") / 2 ** 20
        except OSError:
            pass
    return {**st, "mb": round(got, 1)}


def _stretch(pred):
    """rembg's probability stretch: a nearly empty map stays faint instead of becoming noise."""
    ma, mi = float(pred.max()), float(pred.min())
    if mi >= 0 and ma < _MIN_SUBJECT_PROBABILITY:
        return pred
    if ma == mi:
        return np.clip(pred, 0, 1)
    return (pred - mi) / (ma - mi)


class MatteSegmenter:
    """One loaded ONNX session: a picture -> its soft person matte (H, W) float in [0, 1]."""

    def __init__(self, path):
        import onnxruntime
        opts = onnxruntime.SessionOptions()
        opts.log_severity_level = 3
        self.sess = onnxruntime.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        self.input = self.sess.get_inputs()[0].name

    def classes(self, img):
        """Kept for the automask.Segmenter shape: this model has one class, the matte. Its input is 1024x1024."""
        side = max(img.size)
        if img.size == (side, side):
            canvas, ox, oy = img, 0, 0
        else:
            a = np.asarray(img)
            ox, oy = (side - img.width) // 2, (side - img.height) // 2
            canvas = Image.fromarray(np.pad(a, ((oy, side - img.height - oy), (ox, side - img.width - ox), (0, 0)),
                                            mode="reflect"))
        im = canvas.convert("RGB").resize((1024, 1024), Image.LANCZOS)
        pixels = np.asarray(im)
        levels = np.arange(256, dtype=np.float64) / max(int(pixels.max()), 1e-6)
        tensor = np.empty((1, 3, 1024, 1024), dtype=np.float32)
        for c in range(3):
            tensor[0, c] = (((levels - _MEAN[c]) / _STD[c]).astype(np.float32))[pixels[:, :, c]]
        return self.sess.run(None, {self.input: tensor})[0], (ox, oy, side)

    def mask(self, img):
        out, (ox, oy, side) = self.classes(img)
        pred = out[0, 0].astype(np.float32)
        pred = 1.0 / (1.0 + np.exp(-pred))
        pred = _stretch(pred)
        full = np.asarray(Image.fromarray(pred, "F").resize((side, side), Image.LANCZOS), dtype=np.float32)
        return np.clip(full[oy:oy + img.height, ox:ox + img.width], 0.0, 1.0)

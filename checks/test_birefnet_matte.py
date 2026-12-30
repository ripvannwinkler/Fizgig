"""The high-detail Person finder (dataset/birefnet.py, dataset/automask.py): pinned checkpoints, rembg's preprocessing
at 1024 square, a soft full-size matte (mirrored to a square so a portrait isn't squashed), and guided-filter edges."""
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from fizgig.dataset import automask, birefnet


class _Session:
    """Stands in for onnxruntime: records the tensor shape and returns a constant logit map."""

    def __init__(self, value=2.0):
        self.value = value
        self.shapes = []

    def run(self, outputs, feed):
        x = next(iter(feed.values()))
        self.shapes.append(x.shape)
        return [np.full((1, 1, 1024, 1024), self.value, np.float32)]


def test_variants_are_pinned_and_unknown_falls_back():
    assert birefnet.VARIANTS["lite"]["md5"] == "4fab47adc4ff364be1713e97b7e66334"
    assert birefnet.VARIANTS["portrait"]["md5"] == "c3a64a6abf20250d090cd055f12a3b67"
    assert birefnet.variant("nonsense") is birefnet.VARIANTS[birefnet.DEFAULT]


def test_ensure_model_downloads_checks_and_replaces_a_bad_file(tmp_path, monkeypatch):
    data = b"the pinned model bytes"
    birefnet.VARIANTS["test"] = {"label": "Test", "mb": 1, "file": "test.onnx", "url": "https://example.test/x",
                                 "md5": hashlib.md5(data).hexdigest()}
    monkeypatch.setattr(birefnet.urllib.request, "urlretrieve",
                        lambda url, filename: Path(filename).write_bytes(data))
    try:
        path = Path(birefnet.ensure_model(str(tmp_path), "test", log=lambda _t: None))
        assert path.read_bytes() == data
        assert birefnet.find_model(str(tmp_path), "test") == str(path)
        path.write_bytes(b"corrupt")
        assert Path(birefnet.ensure_model(str(tmp_path), "test", log=lambda _t: None)).read_bytes() == data
    finally:
        birefnet.VARIANTS.pop("test", None)


def test_matte_is_soft_full_size_and_mirrored_to_a_square():
    seg = birefnet.MatteSegmenter.__new__(birefnet.MatteSegmenter)
    seg.sess, seg.input = _Session(), "input"
    m = seg.mask(Image.new("RGB", (40, 20), "red"))
    assert seg.sess.shapes == [(1, 3, 1024, 1024)]
    assert m.shape == (20, 40) and m.dtype == np.float32
    assert np.allclose(m, 1 / (1 + np.exp(-2.0)), atol=1e-4)


def test_probability_stretch_keeps_a_faint_map_faint():
    faint = np.array([[0.01, 0.02]], np.float32)
    strong = np.array([[0.1, 0.9]], np.float32)
    assert np.allclose(birefnet._stretch(faint), faint)
    assert np.allclose(birefnet._stretch(strong), [[0, 1]])


def test_segmenter_uses_the_matte_when_asked(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(automask, "ensure_model", lambda _models, _log: "")
    monkeypatch.setattr(automask.Segmenter, "__init__", lambda self, _model: None)
    monkeypatch.setattr(birefnet, "ensure_model", lambda _models, _key, _log: "")
    monkeypatch.setattr(birefnet, "MatteSegmenter", lambda _path: sentinel)
    seg = automask.Segmenter.load("/models", lambda _t: None, matte="lite")
    assert seg.outline is sentinel and seg.matte == "lite"


def test_guided_filter_stays_soft_and_in_range():
    img = Image.fromarray(np.tile(np.arange(64, dtype=np.uint8) * 4, (64, 1)), "L").convert("RGB")
    m = np.zeros((64, 64), np.float32)
    m[:, 32:] = 1.0
    out = automask.refine_mask(m, img)
    assert out.shape == m.shape and out.min() >= 0 and out.max() <= 1
    assert out[:, :24].mean() < 0.05 and out[:, 40:].mean() > 0.95

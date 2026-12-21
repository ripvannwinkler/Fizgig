"""The person finder's part kinds, conditioned on the person-outline model: inside the outline the multiclass
background is dropped and the part classes renormalize, so a kind never leaks into the backdrop and the kinds
tile the outline."""
import numpy as np

from fizgig.dataset.automask import _condition, kind_mask, mask_from


def _classes():
    # 2x3: left two columns are "person" pixels where background still wins (sheer fabric); right column is backdrop
    cls = np.zeros((2, 3, 6), dtype=np.float32)
    cls[:, 0] = [0.60, 0.10, 0.20, 0.05, 0.05, 0.00]   # background, hair, body, face, clothes, other
    cls[:, 1] = [0.55, 0.00, 0.10, 0.00, 0.30, 0.05]
    cls[:, 2] = [0.95, 0.01, 0.01, 0.01, 0.01, 0.01]
    return cls


def test_condition_renormalizes_inside_outline_only():
    out = _condition(_classes(), np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]], dtype=np.float32))
    assert out[:, 2].max() == 0.0                       # outside the outline: nothing
    assert out[..., 0].max() == 0.0                     # background dropped inside
    assert np.allclose(out[:, :2].sum(-1), 1.0)         # the parts tile the outline


def test_kind_mask_without_outline_is_mask_from():
    cls = _classes()
    for kind in ("person", "head", "body", "clothes", "background", "not_faces"):
        assert np.allclose(kind_mask(cls, None, kind), mask_from(cls, kind))


def test_kind_mask_with_outline_uses_it_for_person_and_background():
    cls = _classes()
    outline = np.array([[1.0, 0.5, 0.0], [1.0, 0.5, 0.0]], dtype=np.float32)
    assert np.allclose(kind_mask(cls, outline, "person"), outline)
    assert np.allclose(kind_mask(cls, outline, "background"), 1.0 - outline)


def test_part_kinds_tile_the_outline():
    cls = _classes()
    outline = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]], dtype=np.float32)
    tiled = kind_mask(cls, outline, "head") + kind_mask(cls, outline, "body_clothes")
    assert np.allclose(tiled[:, :2], 1.0)
    assert np.allclose(tiled[:, 2], 0.0)

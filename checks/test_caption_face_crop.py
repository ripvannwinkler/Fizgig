"""The Captions card's Face Crop button (web/prep_jobs.crop_one): crops just that picture, keeps its mask aligned,
saves in the file's own format, and leaves a copy of the original in originals/ so it can be undone. No face found -
or a mask handed in by mistake - changes nothing."""
import pathlib

import pytest
from PIL import Image

from fizgig.face_utils import _face_info
from fizgig.web import prep_jobs


class _Detector:
    settings_key = "test"

    def __init__(self, boxes):
        self.boxes = boxes

    def detect_from_pil(self, img):
        return [_face_info(*b) for b in self.boxes]

    def get_largest(self, faces):
        return max(faces, key=lambda f: f.area)

    def get_largest_by_gender(self, faces, gender, fallback_to_any=True):
        return self.get_largest(faces)


def _picture(folder, name="a.png"):
    img = Image.new("RGB", (200, 200), "red")
    img.paste("blue", (50, 50, 150, 150))
    img.save(folder / name)
    return folder / name


def test_crops_one_picture_and_its_mask(tmp_path, monkeypatch):
    # a 100 px face with 20% padding is a 140x140 square crop from (30, 30)
    monkeypatch.setattr(prep_jobs, "_face_detector", lambda: _Detector([(50, 50, 150, 150)]))
    pic = _picture(tmp_path)
    mask = Image.new("L", (200, 200), 0)
    mask.paste(255, (0, 0, 200, 100))
    mask.save(tmp_path / "a-masklabel.png")

    r = prep_jobs.crop_one(str(pic), "Largest Face", 20)
    assert r["size"] == [140, 140]
    with Image.open(pic) as im:
        assert im.size == (140, 140) and im.format == "PNG"
        assert im.getpixel((70, 70)) == (0, 0, 255)        # the face is still in the crop
    with Image.open(tmp_path / "a-masklabel.png") as m:
        assert m.size == (140, 140) and m.getpixel((10, 10)) == 255
    with Image.open(tmp_path / "originals" / "a.png") as old:
        assert old.size == (200, 200)                       # nothing was lost
    assert r["time"] > 0


def test_keeps_jpeg_a_jpeg(tmp_path, monkeypatch):
    monkeypatch.setattr(prep_jobs, "_face_detector", lambda: _Detector([(50, 50, 150, 150)]))
    pic = tmp_path / "photo.JPG"
    _picture(tmp_path, pic.name)
    assert prep_jobs.crop_one(str(pic))["size"] == [140, 140]
    with Image.open(pic) as im:
        assert im.size == (140, 140) and im.format == "JPEG"   # /api/media serves image/jpeg for .JPG


def test_no_face_changes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(prep_jobs, "_face_detector", lambda: _Detector([]))
    pic = _picture(tmp_path)
    with pytest.raises(ValueError, match="No face"):
        prep_jobs.crop_one(str(pic))
    with Image.open(pic) as im:
        assert im.size == (200, 200)
    assert not (tmp_path / "originals").exists()


def test_card_thumbnail_refreshes_without_a_mask():
    # faceRun refreshes `pic`, so `pic` must resolve for every picture card: gating it on it.mask left
    # unmasked cards (the usual case) showing the pre-crop picture until a re-render. Only the mask toggle
    # still needs a mask.
    src = (pathlib.Path(__file__).resolve().parents[1] / "src/fizgig/web/static/app.js").read_text()
    assert 'const pic = media.querySelector("img")' in src
    assert "const pic = it.mask ?" not in src
    assert "const maskBtn = it.mask && pic ?" in src


def test_rejects_a_non_picture_and_a_mask(tmp_path, monkeypatch):
    monkeypatch.setattr(prep_jobs, "_face_detector", lambda: _Detector([(50, 50, 150, 150)]))
    (tmp_path / "notes.txt").write_text("x")
    Image.new("L", (200, 200)).save(tmp_path / "a-masklabel.png")
    for name in ("notes.txt", "a-masklabel.png", "missing.png"):
        with pytest.raises(ValueError, match="picture"):
            prep_jobs.crop_one(str(tmp_path / name))

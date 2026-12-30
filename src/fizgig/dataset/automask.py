"""Masks made for masked training: Google's MediaPipe multiclass selfie segmenter (Apache 2.0, 16 MB, downloaded on
first use) run on LiteRT, on the CPU, for which part of a person a pixel is (background / hair / body skin / face
skin / clothes / other accessories). The outline of the person itself comes from U2-Net's human segmentation
model (MIT, 168 MB, downloaded on first use) on ONNX Runtime, also on the CPU: at the multiclass model's
256x256, sheer fabric over skin reads as background and the outline comes out full of holes, while the human
model's outline is solid. The multiclass probabilities are then conditioned on that outline - inside it,
background is dropped and the part classes are renormalized - so the part kinds stay bounded by a real
outline. Without the outline model, the multiclass model alone is used, as before.

It labels every pixel background / hair / body skin / face skin / clothes /
other (accessories), so one pass gives:

- "person": everyone in the picture, hair to clothes (the default);
- "no_clothes": the person without their clothes and accessories (face, hair and skin);
- "head": the face and hair only;
- "body_clothes": the person without the face and hair (body, clothes and accessories);
- "body": the body's skin only - no face, hair, clothes or accessories;
- "clothes": the clothes and accessories only (an outfit LoRA);
- "not_faces": everything but the faces and hair (an outfit, a body, a style LoRA that mustn't learn faces);
- "background": the background only, every person left out (a place or scene LoRA).

With several people in a picture, "subject_only" keeps just the one whose face matches the Look Filter's three
baselines (AdaFace, as the filter scores them): the person outline is split into figures - each pixel goes to the face
nearest it inside its own connected shape - and the figure around the best-matching face is kept.

With the high-detail option, BiRefNet's 1024px person matte replaces U2-Net's 320px outline; MediaPipe still labels
the parts, so all eight kinds work, and a guided filter snaps the soft edges to the picture's own boundaries.

Masks are written beside their pictures as photo-masklabel.png (dataset/masks.py), never over an existing one unless
asked: a mask someone painted by hand stays."""
import hashlib
import os
import urllib.request

import numpy as np
from PIL import Image

from fizgig.dataset.masks import MASK_SUFFIX, MIN_COVER, folder_names, is_mask_file, mask_for
from fizgig.utils.image import flatten
from fizgig.utils.upright import upright

MODEL_NAME = "selfie_multiclass_256x256.tflite"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/"
             "latest/" + MODEL_NAME)
MODEL_SHA256 = "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0"
MODEL_MB = 16
OUTLINE_NAME = "u2net_human_seg.onnx"
OUTLINE_URL = ("https://github.com/danielgatis/rembg/releases/download/v0.0.0/" + OUTLINE_NAME)
OUTLINE_SHA256 = "01eb6a29a5c4d8edb30b56adad9bb3a2a0535338e480724a213e0acfd2d1c73c"
OUTLINE_MB = 168
KINDS = {
    "person": "The person (hair to clothes)",
    "no_clothes": "The person, not their clothes",
    "head": "Just the face and hair",
    "body_clothes": "The body and clothes, not the face or hair",
    "body": "The body's skin, not the face, hair or clothes",
    "clothes": "Just the clothes",
    "not_faces": "Everything but the faces",
    "background": "Just the background, not the people",
}
BACKGROUND, HAIR, BODY, FACE, CLOTHES, OTHER = range(6)


def available():
    """Whether the segmenter's runtime (ai-edge-litert) is installed here."""
    try:
        import ai_edge_litert.interpreter  # noqa: F401
        return True
    except Exception:
        return False


def model_path(models_dir):
    return os.path.join(models_dir, MODEL_NAME)


def ensure_model(models_dir, log=print):
    """The segmenter file, downloaded (and its hash checked) the first time."""
    path = model_path(models_dir)
    if os.path.isfile(path):
        return path
    os.makedirs(models_dir, exist_ok=True)
    log(f"Downloading the person segmenter ({MODEL_MB} MB, once) ...\n")
    tmp = path + ".part"
    urllib.request.urlretrieve(MODEL_URL, tmp)
    with open(tmp, "rb") as f:
        got = hashlib.sha256(f.read()).hexdigest()
    if got != MODEL_SHA256:
        os.remove(tmp)
        raise RuntimeError("the downloaded segmenter isn't the expected file - try again later")
    os.replace(tmp, path)
    return path


def outline_path(models_dir):
    return os.path.join(models_dir, OUTLINE_NAME)


def ensure_outline_model(models_dir, log=print):
    """The person-outline file, downloaded (and its hash checked) the first time."""
    path = outline_path(models_dir)
    if os.path.isfile(path):
        return path
    os.makedirs(models_dir, exist_ok=True)
    log(f"Downloading the person-outline model ({OUTLINE_MB} MB, once) ...\n")
    tmp = path + ".part"
    urllib.request.urlretrieve(OUTLINE_URL, tmp)
    with open(tmp, "rb") as f:
        got = hashlib.sha256(f.read()).hexdigest()
    if got != OUTLINE_SHA256:
        os.remove(tmp)
        raise RuntimeError("the downloaded outline model isn't the expected file - try again later")
    os.replace(tmp, path)
    return path


def outline_available():
    """Whether the outline model's runtime (onnxruntime) is installed here."""
    try:
        import onnxruntime  # noqa: F401
        return True
    except Exception:
        return False


class Segmenter:
    """The multiclass selfie model: a picture -> per-class probabilities at the picture's own size."""

    def __init__(self, path):
        from ai_edge_litert.interpreter import Interpreter
        self.it = Interpreter(model_path=path)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        self.h, self.w = int(self.inp["shape"][1]), int(self.inp["shape"][2])

    def classes(self, img):
        """(H, W, 6) float32 probabilities for a PIL RGB picture, at its own size.

        The picture is padded to a square by mirroring its edges, not squashed into one: squashing a portrait
        (or stretching a landscape) into 256x256 badly distorts the person, and the model calls more of them
        background. The padded square is run and only the picture's own area is kept."""
        side = max(img.size)
        if img.size[0] == side and img.size[1] == side:
            canvas = img
        else:
            a = np.asarray(img)
            ph, pw = (side - img.height) // 2, (side - img.width) // 2
            canvas = Image.fromarray(np.pad(a, ((ph, side - img.height - ph), (pw, side - img.width - pw), (0, 0)),
                                            mode="reflect"))
        x = np.asarray(canvas.resize((self.w, self.h), Image.BILINEAR), np.float32) / 255.0
        self.it.set_tensor(self.inp["index"], x[None])
        self.it.invoke()
        y = self.it.get_tensor(self.out["index"])[0].astype(np.float32)
        if y.min() < 0 or y.max() > 1.0001:                        # logits: softmax them
            y = np.exp(y - y.max(-1, keepdims=True))
            y /= y.sum(-1, keepdims=True)
        full = np.stack([np.asarray(Image.fromarray(y[..., c]).resize(canvas.size, Image.BILINEAR))
                         for c in range(y.shape[-1])], -1)
        if canvas is img:
            return full
        ox, oy = (side - img.width) // 2, (side - img.height) // 2
        return full[oy:oy + img.height, ox:ox + img.width]

    @classmethod
    def load(cls, models_dir, log=print, matte=""):
        """The segmenter with its person outline: BiRefNet's high-detail matte when one is chosen (falling back to
        U2-Net if it can't load), else U2-Net when its runtime is here, else the multiclass model alone."""
        seg = cls(ensure_model(models_dir, log))
        seg.outline, seg.matte = None, ""
        if matte:
            from fizgig.dataset import birefnet
            try:
                if birefnet.available():
                    seg.outline = birefnet.MatteSegmenter(birefnet.ensure_model(models_dir, matte, log))
                    seg.matte = matte
            except Exception as e:
                log(f"  BiRefNet ({matte}) not loaded ({e}) - using the U2-Net outline\n")
        if seg.outline is None and outline_available():
            try:
                seg.outline = OutlineSegmenter(ensure_outline_model(models_dir, log))
            except Exception as e:
                log(f"  person-outline model not loaded ({e}) - masks from the person finder alone\n")
        return seg

    def mask(self, img, kind):
        """The mask (H, W) float in [0, 1] of a kind, from the outline model when it is loaded (see the
        module docstring) and the multiclass model alone otherwise."""
        if self.outline is None:
            return mask_from(self.classes(img), kind)
        return kind_mask(self.classes(img), self.outline.mask(img), kind)


class OutlineSegmenter:
    """U2-Net's human segmentation model: a picture -> the person's outline (H, W) float in [0, 1]."""

    def __init__(self, path):
        import onnxruntime
        opts = onnxruntime.SessionOptions()
        opts.log_severity_level = 3
        self.sess = onnxruntime.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        self.name = self.sess.get_inputs()[0].name

    def mask(self, img):
        im = img.convert("RGB").resize((320, 320), Image.LANCZOS)
        pixels = np.asarray(im)
        levels = np.arange(256, dtype=np.float64) / max(pixels.max(), 1e-6)
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        tensor = np.empty((1, 3, 320, 320), dtype=np.float32)
        for c in range(3):
            tensor[0, c] = ((levels - mean[c]) / std[c]).astype(np.float32)[pixels[:, :, c]]
        pred = self.sess.run(None, {self.name: tensor})[0][:, 0, :, :]
        pred = (pred - pred.min()) / max(pred.max() - pred.min(), 1e-6)
        return np.asarray(Image.fromarray(np.squeeze(pred).astype(np.float32), "F").resize(
            img.size, Image.LANCZOS), dtype=np.float32)


def kind_mask(classes, outline, kind):
    """The mask of a kind from class probabilities `classes` and the person `outline` (None for the multiclass
    model alone): the outline itself for "person", its complement for "background", and the part classes
    conditioned on the outline for the rest."""
    if outline is None:
        return mask_from(classes, kind)
    if kind == "person":
        return outline
    if kind == "background":
        return 1.0 - outline
    return mask_from(_condition(classes, outline), kind)


def _condition(classes, outline):
    """Class probabilities given that a pixel is a person (outline > 0.5): background dropped, the part
    classes renormalized to sum to 1. Outside the outline, all zeros."""
    parts = classes[..., 1:] * (outline[..., None] > 0.5)
    s = parts.sum(-1, keepdims=True)
    s[s == 0] = 1.0
    return np.concatenate([np.zeros_like(classes[..., :1]), parts / s], axis=-1)


def mask_from(classes, kind):
    """The mask (H, W) float in [0, 1] of a kind from the class probabilities."""
    if kind == "person":
        m = 1.0 - classes[..., BACKGROUND]
    elif kind == "no_clothes":
        m = classes[..., FACE] + classes[..., HAIR] + classes[..., BODY]
    elif kind == "body":
        m = classes[..., BODY]
    elif kind == "body_clothes":
        m = classes[..., BODY] + classes[..., CLOTHES] + classes[..., OTHER]
    elif kind == "head":
        m = classes[..., FACE] + classes[..., HAIR]
    elif kind == "clothes":
        m = classes[..., CLOTHES] + classes[..., OTHER]
    elif kind == "background":
        m = classes[..., BACKGROUND]
    elif kind == "not_faces":
        m = 1.0 - (classes[..., FACE] + classes[..., HAIR])
    else:
        raise ValueError(f"unknown mask kind {kind!r}")
    return np.clip(m, 0.0, 1.0)


def keep_figure(mask, person, faces, keep):
    """mask restricted to one figure: `person` (H, W) is everyone's outline, `faces` the face boxes (x1, y1, x2, y2),
    `keep` the index of the face to keep. Each person pixel goes to the nearest face centre within its own connected
    shape (people apart are separate shapes; people touching split between their faces)."""
    import cv2
    solid = (person > 0.5).astype(np.uint8)
    n, labels = cv2.connectedComponents(solid)
    h, w = person.shape
    yy, xx = np.mgrid[0:h, 0:w]
    centres = [((x1 + x2) / 2, (y1 + y2) / 2) for x1, y1, x2, y2 in faces]
    face_comp = [int(labels[min(h - 1, max(0, int(cy))), min(w - 1, max(0, int(cx)))]) for cx, cy in centres]
    own = np.zeros((h, w), bool)
    comp = face_comp[keep]
    if comp == 0 and n > 1:                          # the face centre fell off the outline: the shape most in its box
        x1, y1, x2, y2 = (int(v) for v in faces[keep])
        box = labels[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
        hits = np.bincount(box.ravel(), minlength=n)[1:] if box.size else np.zeros(n - 1)
        comp = int(np.argmax(hits) + 1) if hits.any() else 0
    if comp == 0:
        return mask * 0.0
    region = labels == comp
    rivals = [i for i, c in enumerate(face_comp) if c == comp and i != keep]
    if rivals:
        d_keep = (xx - centres[keep][0]) ** 2 + (yy - centres[keep][1]) ** 2
        d_rival = np.min([(xx - centres[i][0]) ** 2 + (yy - centres[i][1]) ** 2 for i in rivals], axis=0)
        region &= d_keep <= d_rival
    own |= region
    # the soft edge back: keep the mask's own values near the kept figure (a few pixels' grow)
    grown = cv2.dilate(own.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    return mask * grown


def refine_mask(mask, img):
    """A guided filter: the picture's own edges straighten a soft matte's boundary without eating fine detail.
    Guided filtering needs no extra package (cv2.boxFilter), and works on the soft values - not a binary cut."""
    import cv2
    guide = np.asarray(img.convert("L"), np.float32) / 255.0
    src = np.asarray(mask, np.float32)
    k = (17, 17)
    mean_g = cv2.boxFilter(guide, cv2.CV_32F, k)
    mean_s = cv2.boxFilter(src, cv2.CV_32F, k)
    var_g = cv2.boxFilter(guide * guide, cv2.CV_32F, k) - mean_g * mean_g
    cov = cv2.boxFilter(guide * src, cv2.CV_32F, k) - mean_g * mean_s
    a = cov / (var_g + 0.02)
    b = mean_s - a * mean_g
    return np.clip(cv2.boxFilter(a, cv2.CV_32F, k) * guide + cv2.boxFilter(b, cv2.CV_32F, k), 0.0, 1.0)


def preview(folder, kind, models_dir, matte="", shown=(), n=2, side=320):
    """Two pictures with the mask that WOULD be made tinted over them, and nothing written: ([(name, PIL, cover),
    ...], next round's names or None). The same masking as make_folder, minus the save."""
    from fizgig.dataset import birefnet, sammask
    if matte and not birefnet.find_model(models_dir, matte):
        raise ValueError("Download the high-detail model on the masks card first.")
    seg = Segmenter.load(models_dir, log=lambda _t: None, matte=matte)
    pics, fresh = sammask.preview_pictures(folder, shown, n)
    out = []
    for p in pics:
        with Image.open(p) as im:
            img = flatten(upright(im))
        outline = seg.outline.mask(img) if seg.outline is not None else None
        m = kind_mask(seg.classes(img), outline, kind)
        if matte and seg.matte:
            m = refine_mask(m, img)
        pixels = np.asarray(img).astype(np.float32)
        tint = np.array([90, 170, 255], np.float32)
        tinted = np.where(m[..., None] > 0.5, pixels * 0.45 + tint * 0.55, pixels * 0.3)
        pic = Image.fromarray(tinted.clip(0, 255).astype(np.uint8))
        pic.thumbnail((side, side))
        out.append((os.path.basename(p), pic, float(m.mean())))
    return out, fresh


def pictures(folder):
    """The pictures in a folder, in every format training reads (.avif included), masks left out."""
    from fizgig.dataset.image_dataset import IMAGE_EXTENSIONS
    exts = {e.lower() for e in IMAGE_EXTENSIONS}
    names = folder_names(folder)
    return sorted(os.path.join(folder, real) for low, real in names.items()
                  if os.path.splitext(low)[1] in exts and not is_mask_file(low))


def make_folder(folder, kind, models_dir, *, overwrite=False, subject=None, detector=None, log=print, matte=""):
    """Write a mask for every picture in a folder. subject: (embed(PIL crop) -> vector or None, baseline vectors) to
    keep only the matching person in pictures with several faces; detector: a face finder (detect_from_pil).
    matte: a BiRefNet checkpoint key for high-detail outlines instead of U2-Net's. Returns the counts."""
    seg = Segmenter.load(models_dir, log, matte=matte)
    counts = {"made": 0, "kept": 0, "skipped": 0, "no_person": 0}
    pics = pictures(folder)
    from fizgig.dataset.masks import stop_here
    for i, p in enumerate(pics, 1):
        if stop_here(i, len(pics), counts):
            break
        name = os.path.basename(p)
        out = os.path.join(folder, os.path.splitext(name)[0] + MASK_SUFFIX + ".png")
        old = mask_for(p)
        if old and not overwrite:
            counts["kept"] += 1
            continue
        try:
            with Image.open(p) as im:
                img = flatten(upright(im))            # a see-through picture on white, not its hidden colour
        except Exception as e:
            log(f"  {name}: can't be read ({e}) - skipped\n")
            counts["skipped"] += 1
            continue
        cls = seg.classes(img)
        outline = seg.outline.mask(img) if seg.outline is not None else None
        person = outline if outline is not None else mask_from(cls, "person")
        if float(person.mean()) < 0.01:
            log(f"  {name}: no person found - no mask written (it trains as normal)\n")
            counts["no_person"] += 1
            continue
        m = kind_mask(cls, outline, kind)
        note = ""
        if subject is not None and detector is not None and kind not in ("not_faces", "background"):
            faces = [f.bbox for f in (detector.detect_from_pil(img) or [])]
            if len(faces) > 1:
                embed, bases = subject
                scores = []
                for x1, y1, x2, y2 in faces:
                    pw, ph = (x2 - x1) * 0.6, (y2 - y1) * 0.6
                    crop = img.crop((max(0, int(x1 - pw)), max(0, int(y1 - ph)),
                                     min(img.width, int(x2 + pw)), min(img.height, int(y2 + ph))))
                    v = embed(crop)
                    scores.append(-1.0 if v is None else float(np.mean([np.dot(v, b) / (np.linalg.norm(v) *
                                                                         np.linalg.norm(b) + 1e-8) for b in bases])))
                best = int(np.argmax(scores))
                m = keep_figure(m, person, faces, best)
                note = f" (kept 1 of {len(faces)} people: the best match, {scores[best] * 100:.0f}%)"
        if matte and seg.matte:
            m = refine_mask(m, img)
        if float(m.mean()) < MIN_COVER:
            log(f"  {name}: nothing of that kind found{note} - no mask written (it trains as normal)\n")
            counts["no_person"] += 1
            continue
        if old and os.path.normcase(old) != os.path.normcase(out):
            os.remove(old)                       # replaced: one mask per picture
        Image.fromarray((m * 255).round().astype(np.uint8), "L").save(out)
        counts["made"] += 1
        log(f"  {name} -> {os.path.basename(out)}{note}\n")
        if i % 20 == 0:
            log(f"{i} of {len(pics)} pictures\n")
    return counts

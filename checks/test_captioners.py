"""Captioners speak Fizgig's language, and never load in a training run.

Every registered captioner declares what Fizgig needs to run it safely (kind, files pinned, the memory it needs), its
class is importable and has the three methods, and a stub captioner goes through the worker's own path to a written
caption file. And the memory rule (fizgig/captioners/__init__.py): no training code imports the captioner package, so
no captioner can enter a run's memory plan."""
import ast
import os
import re
from pathlib import Path

import pytest

from fizgig import captioners
from fizgig.captioners import (KINDS, Captioner, CaptionerDescription, CaptionRequest, CaptionResult, HFRepo,
                               PrefFile, RemoteAPI, finish, with_trigger)

SRC = Path(__file__).resolve().parents[1] / "src" / "fizgig"


@pytest.mark.parametrize("d", captioners.CAPTIONERS, ids=lambda d: d.key)
def test_each_captioner_declares_what_fizgig_needs(d):
    assert re.fullmatch(r"[a-z0-9_]+", d.key)
    assert d.label and d.kind in KINDS and d.licence
    assert re.fullmatch(r"fizgig\.captioners\.[a-z0-9_]+:[A-Za-z0-9_]+", d.module)
    if isinstance(d.files, HFRepo):                      # pinned: a change upstream can't swap the files
        assert d.vram_gb > 0
        assert d.files.repo and re.fullmatch(r"[0-9a-f]{40}", d.files.revision)
        assert d.blurb and d.size_gb > 0, "Preferences lists it with a few words and its size"
        assert not d.files.code_revision or re.fullmatch(r"[0-9a-f]{40}", d.files.code_revision)
    elif isinstance(d.files, RemoteAPI):                 # remote HTTP vision API (e.g. llama-swap on GPU 0)
        assert d.vram_gb >= 0
        assert d.files.base_url.startswith(("http://", "https://")) and d.files.model
    else:
        assert d.vram_gb > 0
        assert isinstance(d.files, PrefFile) and d.files.pref
    assert not d.tasks or d.default_task in d.tasks
    if d.precisions:                                     # best first; vram_gb is what it needs at its smallest
        needs = [g for _n, g in d.precisions]
        assert needs == sorted(needs, reverse=True) and d.vram_gb == needs[-1]
    assert not (d.kind == "tags" and d.instruction), "a tagger doesn't follow instructions"


def test_keys_and_labels_are_unique():
    keys = [d.key for d in captioners.CAPTIONERS]
    labels = [d.label for d in captioners.CAPTIONERS]
    assert len(set(keys)) == len(keys) and len(set(labels)) == len(labels)


@pytest.mark.parametrize("d", captioners.CAPTIONERS, ids=lambda d: d.key)
def test_each_class_has_the_three_jobs(d):
    mod, _, cls = d.module.partition(":")
    path = SRC.parent / Path(*mod.split(".")).with_suffix(".py")
    tree = ast.parse(path.read_text(encoding="utf-8"))          # read, not imported: no torch / model code here
    node = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls), None)
    assert node is not None, f"{cls} not in {path.name}"
    methods = {n.name for n in node.body if isinstance(n, ast.FunctionDef)}
    assert {"load", "caption"} <= methods
    assert any(isinstance(b, ast.Name) and b.id == "Captioner" for b in node.bases)


def test_training_code_never_imports_captioners():
    """The memory rule: a captioner loads only in the Captions tab's worker. Training (families/, training/, every
    model package's trainer path) must not import fizgig.captioners - auto-recaption calls Qwen3-VL directly."""
    bad = []
    for sub in ("families", "training", "networks", "modules", "dataset"):
        for f in (SRC / sub).rglob("*.py"):
            text = f.read_text(encoding="utf-8", errors="replace")
            if re.search(r"\bfizgig\.captioners\b|from fizgig import captioners", text):
                bad.append(str(f.relative_to(SRC)))
    assert not bad, f"training code imports the captioner registry: {bad}"


@pytest.mark.parametrize("d", [d for d in captioners.CAPTIONERS if d.prompt_types or d.prompt_extras],
                         ids=lambda d: d.key)
def test_a_captioners_own_prompt_menu(d):
    assert d.instruction, "a prompt menu only makes sense for a captioner that follows an instruction"
    for t in d.prompt_types:
        assert len(t) == 4 and "{word_count}" in t[2] and "{length}" in t[3] and "{" not in t[1]
    assert not d.prompt_lengths or (d.prompt_lengths[0] == "any" and d.default_length in d.prompt_lengths)
    labels = [x[0] for x in d.prompt_extras]
    assert len(set(labels)) == len(labels)
    for _label, text, _on in d.prompt_extras:
        assert set(re.findall(r"{(\w+)}", text)) <= {"name"}
    assert not any(re.search(r"profanity|vulgar", x[1], re.I) for x in d.prompt_extras)


def test_pick_precision():
    from fizgig.captioners import pick_precision
    d = CaptionerDescription(key="x", label="x", kind="sentences", module="fizgig.captioners.x:X",
                             files=HFRepo("a/b", "0" * 40), licence="MIT", vram_gb=8.0,
                             precisions=(("bf16", 19.0), ("nf4", 8.0)))
    assert pick_precision(d, 30.0) == "bf16" and pick_precision(d, 12.0) == "nf4"
    assert pick_precision(d, 4.0) == "nf4" and pick_precision(d, None) == "bf16"
    assert pick_precision(captioners.get("florence2_base"), 30.0) == ""


def test_finish_tags_and_sentences():
    tags = CaptionResult(tags=[("smile", 0.9), ("long_hair", 0.8), ("watermark", 0.95), ("hat", 0.2)])
    assert finish(tags, threshold=0.35, leave_out=["watermark"]) == "smile, long hair"
    assert finish(tags, threshold=0.35, underscores=True) == "watermark, smile, long_hair"
    assert finish(CaptionResult(text="  a  woman\non a beach ")) == "a woman on a beach"
    assert with_trigger("a woman", "zwxem") == "zwxem, a woman"
    assert with_trigger("a woman", "") == "a woman" and with_trigger("", "zwxem") == ""


class _Stub(Captioner):
    def load(self):
        self.loaded = True

    def caption(self, image, request):
        assert image.mode == "RGB"                         # Fizgig hands an upright RGB picture, see-through on white
        assert image.getpixel((0, 0)) == (255, 255, 255)
        return CaptionResult(tags=[("1girl", 0.9), ("solo", 0.6), ("blurry", 0.1)])


def test_a_stub_captioner_goes_through_the_worker(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from PIL import Image

    from fizgig.scripts import batch_caption as bc
    desc = CaptionerDescription(key="stub", label="Stub tagger", kind="tags", module="x:_Stub",
                                files=HFRepo("a/b", "0" * 40), licence="MIT", vram_gb=1.0)
    monkeypatch.setattr(captioners, "get", lambda k, url="": desc if k == "stub" else None)
    monkeypatch.setattr(captioners, "make", lambda d, dev, files, precision="": _Stub(d, dev, files, precision))
    monkeypatch.setattr(bc, "_download_first", lambda d, files: None)      # its repo is made up: nothing to fetch
    img = tmp_path / "a.png"
    Image.new("RGBA", (16, 16), (0, 0, 0, 0)).save(img)      # see-through: must reach the captioner as white
    (tmp_path / "list.txt").write_text(str(img) + "\n", encoding="utf-8")
    state = bc._load_state_from_config({"captioner": "stub"}, "cpu")
    assert state.captioner.files["revision"] == "0" * 40 and state.captioner.loaded
    bc._run_job(state, {"list_file": str(tmp_path / "list.txt"), "trigger": "zwxem", "caption_ext": ".txt"})
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "zwxem, 1girl, solo"
    bc.free(state)
    assert state.captioner is None


def test_captions_tab_offers_the_registry(monkeypatch):
    from fizgig.web import captions
    monkeypatch.setattr(captioners, "_llama_swap_ids", lambda url: ())   # no server: the seed alone
    with_file = captions.options({}, "qwen.safetensors")
    without = captions.options({}, "")
    assert with_file["models"] == [d.label for d in captioners.CAPTIONERS]
    assert with_file["default_model"] == captioners.get("qwen3vl").label
    assert captioners.get("qwen3vl").label not in without["models"]       # its file isn't set
    assert captions.need_gb(captioners.get("florence2_base").label) == 2.5
    assert captions.need_gb(captioners.get("llama_swap_qwen38_27b").label) == 0.0


def test_llama_swap_menu_fills_from_the_server(monkeypatch):
    """The registry's llama-swap entries are a seed: the menu offers the server's vision lanes now - a seed entry
    whose model is gone drops out, other lanes appear under their own key and label, and a curated sibling of a new
    lane (a …-gpu1 of a curated …-gpu0 model) shares its token headroom."""
    seed = [d for d in captioners.CAPTIONERS if isinstance(d.files, RemoteAPI)]
    kept, dropped = seed[1].files.model, seed[0].files.model
    fake = {kept, "bas-brand-new-27b-mm-gpu0", "bas-brand-new-27b-mm-gpu1"}
    mu = next((d for d in seed if d.files.thinking_headroom), None)
    if mu:
        fake.add(re.sub(r"-gpu\d+$", "-gpu1", mu.files.model))
    monkeypatch.setattr(captioners, "_llama_swap_ids", lambda url: tuple(sorted(fake)))
    offered = captioners.offered_captioners()
    labels = [d.label for d in offered]
    assert seed[0].label not in labels                    # its model isn't on the server any more
    assert seed[1].label in labels                        # the seed entry the server lists keeps its place
    synth = {d.label: d for d in offered if d.label.startswith("llama-swap: bas-brand-new")}
    assert set(synth) == {"llama-swap: bas-brand-new-27b-mm-gpu0", "llama-swap: bas-brand-new-27b-mm-gpu1"}
    for d in synth.values():
        assert re.fullmatch(r"[a-z0-9_]+", d.key) and d.vram_gb == 0.0 and d.instruction
        assert d.files.model == d.label[len("llama-swap: "):]
    if mu:
        sib = next((d for d in offered
                    if d.label == "llama-swap: " + re.sub(r"-gpu\d+$", "-gpu1", mu.files.model)), None)
        assert sib is not None and sib.files.thinking_headroom == mu.files.thinking_headroom
    assert captioners.get(synth["llama-swap: bas-brand-new-27b-mm-gpu1"].key).files.model.endswith("-gpu1")


def test_llama_swap_menu_falls_back_to_the_seed(monkeypatch):
    """An unreachable llama-swap offers the whole seed in the registry's order; Preferences' llama_swap_url picks
    the server, and a seed entry offered from another URL is moved there."""
    monkeypatch.setattr(captioners, "_llama_swap_ids", lambda url: ())
    assert [d.label for d in captioners.offered_captioners("http://nowhere/v1")] == \
        [d.label for d in captioners.CAPTIONERS]
    assert captioners.llama_swap_url({"llama_swap_url": "http://elsewhere:1234/v1/"}) == "http://elsewhere:1234/v1"
    assert captioners.llama_swap_url({}) == captioners.LLAMA_SWAP_URL_DEFAULT
    seed = [d for d in captioners.CAPTIONERS if isinstance(d.files, RemoteAPI)]
    monkeypatch.setattr(captioners, "_llama_swap_ids", lambda url: (seed[0].files.model,))
    assert all(d.files.base_url == "http://elsewhere/v1"
               for d in captioners.llama_swap_captioners("http://elsewhere/v1"))


def test_llama_swap_captioner_builds_payload_and_cleans_response(monkeypatch):
    import json
    from PIL import Image
    from fizgig.captioners.llama_swap import LlamaSwapCaptioner

    seen = []

    class _Resp:
        def __init__(self, body):
            self._body = json.dumps(body).encode("utf-8")

        def read(self):
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=0):
        seen.append((req.get_method(), req.full_url, json.loads(req.data.decode("utf-8")) if req.data else None))
        if req.get_method() == "GET":
            return _Resp({"data": [{"id": "bas-qwen3.8-27b-quasar-mm-gpu0"}]})
        return _Resp({
            "choices": [{"message": {"content": '<think>quiet</think> "This image shows a woman in a red coat."'}}]
        })

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    desc = captioners.get("llama_swap_qwen38_27b")
    cap = LlamaSwapCaptioner(desc, "cpu", {"base_url": desc.files.base_url, "model": desc.files.model})
    cap.load()
    res = cap.caption(Image.new("RGB", (64, 64), (120, 80, 40)),
                      CaptionRequest(instruction="Describe briefly.", max_new_tokens=90))
    assert res.text == "a woman in a red coat."
    assert seen[0][0] == "GET" and seen[0][1].endswith("/models")
    method, url, body = seen[1]
    assert method == "POST" and url.endswith("/chat/completions")
    assert body["model"] == "bas-qwen3.8-27b-quasar-mm-gpu0"
    assert body["max_tokens"] == 90
    assert body["reasoning_effort"] == "none" and body["enable_thinking"] is False
    assert body["messages"][0]["content"][0]["type"] == "image_url"
    assert body["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert body["messages"][0]["content"][1] == {"type": "text", "text": "Describe briefly."}

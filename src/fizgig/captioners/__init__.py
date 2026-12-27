"""Captioners: the models that write a picture's caption on the Captions tab, each in Fizgig's language.

A captioner is a description (what it is: its kind, its files, the memory it needs, what it accepts) plus a small class
with three jobs - load(), caption(picture, request) -> CaptionResult, unload(). Fizgig does everything else: the files'
download, the worker process, batching, progress and Stop, Overwrite, detail crops, the trigger word, a tagger's
threshold and left-out tags, and writing the caption files. A captioner never writes a file, reads Preferences or sees
a folder: it is handed one upright RGB picture and gives back words. See docs/ADDING_A_CAPTIONER.md.

THE MEMORY RULE (Peter, 9 Nov 2026 - not to be broken): a captioner here runs only in the Captions tab's own worker
process (fizgig.scripts.batch_caption), which exits to free its memory. None ever loads in a training run, so no
training memory plan, block swap or Studio plan has to know about it. Auto-recaption inside a run stays on the one
captioner the training plans already fit around - Krea 2's Qwen3-VL-4B, or a secondary captioning file of the same
architecture (web.captions.captioner_problem checks its header) - and calls it directly (families/loss_watch.py), not
through this registry. checks/test_captioners.py fails if training code imports this package.
"""
from __future__ import annotations

import importlib
import json
import re
import threading
import time
import urllib.request
from dataclasses import dataclass, field, replace

KINDS = ("sentences", "tags")


@dataclass(frozen=True)
class HFRepo:
    """Files a captioner downloads itself from Hugging Face, pinned so a change upstream can't swap them."""
    repo: str
    revision: str
    code_revision: str = ""          # trust_remote_code models: the pinned code revision, when it differs


@dataclass(frozen=True)
class PrefFile:
    """A file Preferences already holds (the Captions tab resolves it; web.server.captioner_for for "captioner")."""
    pref: str


@dataclass(frozen=True)
class RemoteAPI:
    """An OpenAI-compatible HTTP vision endpoint (e.g. local llama-swap on another GPU)."""
    base_url: str
    model: str
    extra_body: tuple = ()           # ((key, value), ...) merged into the /chat/completions payload
    thinking_headroom: int = 0       # extra max_tokens for models that always emit a short reasoning trace


@dataclass(frozen=True)
class CaptionerDescription:
    key: str                         # stable id: saved settings and the worker refer to it
    label: str                       # what the model menu shows
    kind: str                        # "sentences" or "tags"
    module: str                      # "fizgig.captioners.<file>:<Class>", imported only inside the worker
    files: HFRepo | PrefFile | RemoteAPI
    licence: str
    vram_gb: float                   # what it needs on the card at its smallest (checked beside a running run)
    size_gb: float = 0.0             # its download, for the hint
    tasks: tuple = ()                # a fixed menu of tasks the model understands (Florence's <CAPTION>...), first = default
    default_task: str = ""
    instruction: bool = False        # follows a written instruction (the Captions tab's task menu + edit box)
    frames: int = 1                  # how many frames of a clip it can look at together (#351): above 1, caption()
                                     # may be handed a list of pictures, a clip's frames in order
    hint: str = ""                   # one line for the model menu's hint
    blurb: str = ""                  # a few words on what it's good for (Preferences' Other captioning models)
    download_skip: tuple = ()        # repo files its class never loads (a second copy of the weights...): the
                                     # Download button leaves them out
    precisions: tuple = ()           # ((name, vram_gb), ...) best first, when it loads in more than one way: the
                                     # worker picks the first that fits the card's free memory (pick_precision)
    # An instruction captioner's own prompt menu, shown under Fizgig's instruction tasks (the page builds the text):
    prompt_types: tuple = ()         # ((label, any length, "{word_count}" words, "{length}" word), ...) templates
    prompt_lengths: tuple = ()       # the Length menu: words ("long") and word counts ("120"); first = "any"
    default_length: str = ""
    prompt_extras: tuple = ()        # ((label, sentence, ticked by default), ...) added to any instruction; "{name}"
                                     # in a sentence is the trigger word (that sentence left out when there is none)


@dataclass
class CaptionRequest:
    """What Fizgig asks for one picture."""
    task: str = ""                   # one of the description's tasks, when it has them
    instruction: str = ""            # the instruction, for a captioner that follows one
    max_new_tokens: int = 120


@dataclass
class CaptionResult:
    """What a captioner gives back: sentences as text, or tags with their scores (0-1)."""
    text: str = ""
    tags: list = field(default_factory=list)      # [(tag, score)], any order


class Captioner:
    """The class a captioner implements. Fizgig constructs it with its description, the device ("cuda" / "cpu"), its
    files ({"repo", "revision", "code_revision"} or {"path"}) and, for one with precisions, the one to load in; calls
    load() once, caption() per picture, and unload() before the worker exits."""

    def __init__(self, desc: CaptionerDescription, device: str, files: dict, precision: str = ""):
        self.desc, self.device, self.files, self.precision = desc, device, files, precision

    @classmethod
    def fetch(cls, desc: "CaptionerDescription", files: dict) -> None:
        """Download everything load() will need, so it then works offline: by default the pinned snapshot without
        desc.download_skip. A captioner whose first use caches more than its own files - a trust_remote_code model's
        code, which can live in another repo - overrides this to fetch that too (FlorenceCaptioner)."""
        # through hf_public, as every other download: a saved Hugging Face login that has expired is sent with the
        # request even for a public repo and gets a 401, so it is tried once more without the login (#474)
        from fizgig.utils import hf_public
        hf_public.snapshot(repo_id=files["repo"], revision=files["revision"],
                           ignore_patterns=list(desc.download_skip) or None)

    def load(self) -> None:
        raise NotImplementedError

    def caption(self, image, request: CaptionRequest) -> CaptionResult:
        raise NotImplementedError

    def unload(self) -> None:
        pass


def finish(result: CaptionResult, *, threshold: float = 0.35, leave_out=(), underscores: bool = False) -> str:
    """Fizgig's side: a result as caption text. Tags: those scoring at least `threshold`, best first, minus any in
    `leave_out` (case-insensitive), underscores as spaces unless asked to keep them. "" when nothing is left."""
    if result.tags:
        drop = {str(t).strip().lower().replace(" ", "_") for t in leave_out if str(t).strip()}
        keep = [t for t, s in sorted(result.tags, key=lambda ts: -float(ts[1]))
                if float(s) >= threshold and str(t).lower().replace(" ", "_") not in drop]
        return ", ".join(t if underscores else str(t).replace("_", " ") for t in keep)
    return " ".join(str(result.text or "").split())


def pick_precision(desc: CaptionerDescription, free_gb: float | None) -> str:
    """The best of a captioner's precisions that fits `free_gb` (None: not on a GPU - the first), else its smallest;
    "" for one with a single way to load."""
    if not desc.precisions:
        return ""
    if free_gb is None:
        return desc.precisions[0][0]
    return next((n for n, need in desc.precisions if need <= free_gb), desc.precisions[-1][0])


def with_trigger(caption: str, trigger: str) -> str:
    """The trigger word first, as every Fizgig caption has it."""
    trigger = str(trigger or "").strip()
    return f"{trigger}, {caption}" if trigger and caption else (caption or "")


# ---- the registry --------------------------------------------------------------------------------------------
from fizgig.captioners.registry import CAPTIONERS  # noqa: E402  (descriptions only: no torch, no model code)

_BY_KEY = {d.key: d for d in CAPTIONERS}
_BY_LABEL = {d.label: d for d in CAPTIONERS}


def get(key_or_label: str, llama_swap_url: str = "") -> CaptionerDescription | None:
    """A description by key or label: the registry's, or one of the llama-swap lanes the server lists now."""
    d = _BY_KEY.get(key_or_label) or _BY_LABEL.get(key_or_label)
    if d is not None:
        return d
    for cand in llama_swap_captioners(llama_swap_url):
        if cand.key == key_or_label or cand.label == key_or_label:
            return cand
    return None


def captioner_class(desc: CaptionerDescription):
    """Its class, imported now (inside the worker)."""
    mod, _, cls = desc.module.partition(":")
    return getattr(importlib.import_module(mod), cls)


def make(desc: CaptionerDescription, device: str, files: dict, precision: str = "") -> Captioner:
    """The captioner's class, imported now (inside the worker) and constructed."""
    mod, _, cls = desc.module.partition(":")
    return getattr(importlib.import_module(mod), cls)(desc, device, files, precision)


# ---- the llama-swap menu, filled from the server ---------------------------------------------------------------------
# registry.py's llama-swap entries are a curated seed: their labels, hints and token headroom. The Captions and
# Samples tabs offer what the server serves now - GET <url>/models, the vision lanes only - so a lane added or
# renamed in llama-swap's config appears without editing Fizgig, and a seed entry whose model the server no longer
# lists drops out. An unreachable server offers the whole seed, as before. The URL is Preferences' llama_swap_url.

LLAMA_SWAP_URL_DEFAULT = "http://127.0.0.1:8090/v1"
_LLAMA_SWAP_MODULE = "fizgig.captioners.llama_swap:LlamaSwapCaptioner"
_LS_TTL = 30.0                                    # seconds: the page asks often, lanes change rarely
_ls_lock = threading.Lock()
_ls_cache = {"url": "", "at": 0.0, "ids": ()}     # the last fetch's vision model ids


def llama_swap_url(prefs=None) -> str:
    """The llama-swap server's URL: Preferences' llama_swap_url, else Fizgig's default."""
    return str((prefs or {}).get("llama_swap_url") or "").strip().rstrip("/") or LLAMA_SWAP_URL_DEFAULT


def _llama_swap_ids(url: str) -> tuple:
    """The server's vision-capable model ids, cached for _LS_TTL seconds; () when it can't be reached."""
    with _ls_lock:
        if _ls_cache["url"] == url and time.monotonic() - _ls_cache["at"] < _LS_TTL:
            return _ls_cache["ids"]
    try:
        req = urllib.request.Request(f"{url}/models", method="GET")
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        ids = tuple(m["id"] for m in (data.get("data") or [])
                    if isinstance(m, dict) and m.get("id")
                    and ((m.get("capabilities") or {}).get("vision")
                         or "image" in (((m.get("architecture") or {}).get("input_modalities")) or ())))
    except Exception:
        ids = ()                                  # unreachable: the menu offers the seed, and load() explains later
    with _ls_lock:
        _ls_cache.update(url=url, at=time.monotonic(), ids=ids)
    return ids


def _llama_swap_key(model_id: str) -> str:
    """A stable key for a model id: lanes are named in caps, dots and dashes; keys are [a-z0-9_]."""
    return "llama_swap_" + re.sub(r"[^a-z0-9]+", "_", str(model_id).lower()).strip("_")


def _llama_swap_desc(url: str, model_id: str) -> CaptionerDescription:
    """One lane the server lists that the seed doesn't cover. A curated sibling of the same base name (a …-gpu1 lane
    of a curated …-gpu0 model) shares its token tweaks."""
    base = re.sub(r"-(?:gpu\d+|\d+)$", "", str(model_id))
    headroom, extra = 0, ()
    for d in CAPTIONERS:
        if isinstance(d.files, RemoteAPI) and re.sub(r"-(?:gpu\d+|\d+)$", "", d.files.model) == base:
            headroom, extra = d.files.thinking_headroom, d.files.extra_body
            break
    return CaptionerDescription(
        key=_llama_swap_key(model_id), label=f"llama-swap: {model_id}", kind="sentences", module=_LLAMA_SWAP_MODULE,
        files=RemoteAPI(url, model_id, extra_body=extra, thinking_headroom=headroom),
        licence="", vram_gb=0.0, instruction=True, frames=8,
        hint="Served by the local llama-swap server (0 GB on Fizgig's GPU; can caption while another card trains).")


def _at_url(d: CaptionerDescription, url: str) -> CaptionerDescription:
    """A seed entry at the configured URL (its own files point at Fizgig's default llama-swap)."""
    if d.files.base_url.rstrip("/") == url:
        return d
    return replace(d, files=replace(d.files, base_url=url))


def llama_swap_captioners(url: str = "") -> list:
    """The llama-swap captioners offered now, in menu order: the seed entries whose model the server still serves,
    then one per other vision lane. Unreachable: the whole seed."""
    url = str(url or "").strip().rstrip("/") or LLAMA_SWAP_URL_DEFAULT
    seed = [d for d in CAPTIONERS if isinstance(d.files, RemoteAPI)]
    ids = _llama_swap_ids(url)
    if not ids:
        return [_at_url(d, url) for d in seed]
    out, seen = [], set()
    for d in seed:
        if d.files.model in ids:
            out.append(_at_url(d, url))
            seen.add(d.files.model)
    out.extend(_llama_swap_desc(url, m) for m in sorted(set(ids) - seen))
    return out


def offered_captioners(url: str = "") -> list:
    """CAPTIONERS in the menu's order, the llama-swap entries replaced by what the server offers now."""
    seed_keys = {d.key for d in CAPTIONERS if isinstance(d.files, RemoteAPI)}
    group, out, placed = llama_swap_captioners(url), [], False
    for d in CAPTIONERS:
        if d.key in seed_keys:
            if not placed:
                out.extend(group)
                placed = True
            continue
        out.append(d)
    return out

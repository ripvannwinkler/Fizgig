"""Generate N+1 sample prompts (N matching the training captions' style + 1 wildcard) via a RemoteAPI captioner."""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request

from fizgig import captioners
from fizgig.captioners import RemoteAPI
from fizgig.web import captions as web_captions

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_LEAD_NUM_RE = re.compile(r"^\s*(?:\d+[.)]\s*|[-*•]\s*)")
_MAX_SAMPLES = 24


def models(url: str = "") -> list[dict]:
    """RemoteAPI captioners that can generate sample prompts over HTTP (0 GB on Fizgig's GPU): exactly the llama-swap
    lanes the server's own model list offers now."""
    return [{"key": d.key, "label": d.label} for d in captioners.offered_captioners(url)
            if isinstance(d.files, RemoteAPI)]


def _resolve_model(key_or_label: str, url: str = ""):
    """Pick a RemoteAPI captioner by key/label, or default to the first offered one."""
    d = captioners.get(key_or_label, url) if key_or_label else None
    if d is not None and isinstance(d.files, RemoteAPI):
        return d
    for cand in captioners.offered_captioners(url):
        if isinstance(cand.files, RemoteAPI):
            return cand
    raise ValueError("No llama-swap / remote captioner is configured.")


def _collect_captions(folder: str, ext: str = ".txt", limit: int = _MAX_SAMPLES) -> list[str]:
    """Sample up to `limit` unique first-line captions spread evenly across `folder` (and immediate sub-folders if
    top-level has none)."""
    ext = web_captions.caption_ext(ext)
    if not folder or not os.path.isdir(folder):
        return []

    def _from_dir(d: str) -> list[str]:
        try:
            names = sorted(n for n in os.listdir(d)
                           if n.lower().endswith(ext.lower()) and not n.lower().endswith(".lyrics.txt"))
        except OSError:
            return []
        return [os.path.join(d, n) for n in names if os.path.isfile(os.path.join(d, n))]

    files = _from_dir(folder)
    if not files:
        try:
            subs = sorted(os.path.join(folder, n) for n in os.listdir(folder)
                          if not n.startswith(".") and n not in ("removed", "originals", "excluded_duplicates")
                          and os.path.isdir(os.path.join(folder, n)))
        except OSError:
            subs = []
        for s in subs:
            files.extend(_from_dir(s))

    seen: set[str] = set()
    lines: list[str] = []
    for fp in files:
        try:
            raw = web_captions.read_text(fp)
        except OSError:
            continue
        first = next((ln.strip() for ln in raw.splitlines() if ln.strip()), "")
        if first and first not in seen:
            seen.add(first)
            lines.append(first)

    if len(lines) <= limit:
        return lines
    step = len(lines) / limit
    return [lines[min(len(lines) - 1, int(i * step))] for i in range(limit)]


def _clean_line(text: str) -> str:
    s = _LEAD_NUM_RE.sub("", " ".join(str(text or "").split())).strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        s = s[1:-1].strip()
    return s


def _parse_response(raw: str, count: int) -> tuple[list[str], str]:
    """Extract (N matched prompts, 1 wildcard prompt) from the LLM reply."""
    text = _THINK_RE.sub("", raw or "").strip()
    text = _FENCE_RE.sub("", text).strip()

    obj = None
    try:
        obj = json.loads(text)
    except ValueError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
            except ValueError:
                obj = None

    if isinstance(obj, dict):
        matched_raw = obj.get("matched") or obj.get("in_style") or obj.get("prompts") or []
        wildcard_raw = obj.get("wildcard") or obj.get("different") or obj.get("flexibility") or ""
        if isinstance(wildcard_raw, list):
            wildcard_raw = wildcard_raw[0] if wildcard_raw else ""
        matched = [_clean_line(x) for x in matched_raw if _clean_line(x)]
        wildcard = _clean_line(wildcard_raw)
        if matched and wildcard:
            return matched[:count], wildcard

    # Fallback: plain lines, last line treated as the wildcard
    lines = [_clean_line(ln) for ln in text.splitlines() if _clean_line(ln)]
    if len(lines) >= 2:
        return lines[:count], lines[-1]
    raise RuntimeError("Could not parse sample prompts from the model's reply.")


def _build_prompt(samples: list[str], count: int, trigger: str, extra: str) -> str:
    numbered = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(samples))
    trig_line = (
        f'Literal trigger phrase (keep exact spelling and casing verbatim in every prompt): "{trigger}"'
        if trigger else
        "Preserve the exact trigger word/phrase and casing used in the training captions."
    )
    extra_line = f"\nAdditional user direction: {extra.strip()}\n" if extra and extra.strip() else ""
    return (
        "You are writing preview/sample prompts to evaluate a LoRA during training.\n\n"
        f"{trig_line}\n\n"
        "Here are sample training captions from the dataset showing the exact style, phrasing, length, "
        "detail level, and trigger placement:\n"
        f"{numbered}\n"
        f"{extra_line}\n"
        f"Generate exactly {count + 1} single-line prompts returned as strict JSON with keys "
        '"matched" (array of strings) and "wildcard" (single string):\n'
        f'- "matched": exactly {count} NEW prompts that closely match the training captions\' style, tone, '
        "token length, detail level, lighting/framing conventions, and literal trigger placement, while using "
        "fresh combinations of pose, clothing, setting, and lighting (do not copy any training caption verbatim).\n"
        '- "wildcard": exactly 1 completely different prompt designed to test LoRA flexibility and generalization. '
        "Keep the exact same literal trigger phrase (same spelling and casing), but break out of the dataset's "
        "usual environment, lighting, composition, mood, or caption shape (for example, placing the trigger naturally "
        "mid-sentence in a vivid, novel scene unlike the training captions).\n\n"
        "Rules:\n"
        "- Every prompt must be a single plain-text line with no numbering, labels, or markdown.\n"
        "- Do NOT use placeholder tokens like {trigger} — write the literal trigger phrase itself.\n"
        "- Output ONLY the JSON object, with no prose before or after it."
    )


def generate(folder: str, *, count: int = 3, model: str = "", trigger: str = "", ext: str = ".txt",
             extra: str = "", url: str = "") -> dict:
    """Generate `count` caption-style prompts + 1 wildcard flexibility prompt from `folder`'s captions."""
    count = max(1, min(12, int(count or 3)))
    if not folder or not os.path.isdir(folder):
        raise ValueError("Choose the training folder on the Start tab first.")

    samples = _collect_captions(folder, ext)
    if not samples:
        raise ValueError(f"No caption files ({web_captions.caption_ext(ext)}) found in the training folder yet. "
                         "Caption a few images first so I can match their style.")

    desc = _resolve_model(model, url)
    api: RemoteAPI = desc.files
    trigger = str(trigger or "").strip().rstrip(",").strip()
    prompt_text = _build_prompt(samples, count, trigger, extra)

    payload = {
        "model": api.model,
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": max(512, (count + 1) * 140) + int(api.thinking_headroom or 0),
        "temperature": 0.7,
        "top_p": 0.9,
        "reasoning_effort": "none",
        "enable_thinking": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    payload.update(dict(api.extra_body or ()))

    url = f"{api.base_url.rstrip('/')}/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace").strip()[:300]
        raise RuntimeError(f"llama-swap HTTP {exc.code}: {detail}") from exc
    except Exception as exc:
        raise RuntimeError(f"Could not reach llama-swap at {api.base_url}: {exc}") from exc

    choices = data.get("choices") or []
    msg = (choices[0].get("message") or {}) if choices else {}
    raw = msg.get("content") or ""
    matched, wildcard = _parse_response(raw, count)
    prompts = matched + [wildcard]
    return {
        "prompts": prompts,
        "matched": matched,
        "wildcard": wildcard,
        "model": desc.label,
        "trigger": trigger,
        "sampled_captions": len(samples),
    }

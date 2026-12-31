"""Tests for Samples-tab N+1 sample prompt generation via RemoteAPI (llama-swap) captioners."""
import json

import pytest

from fizgig.web import sample_gen


def test_models_lists_only_remote_api_captioners(monkeypatch):
    from fizgig import captioners
    monkeypatch.setattr(captioners, "_llama_swap_ids",
                        lambda url: ("bas-qwen4-35b-a3b-swift-mm-gpu0", "bas-gemma-4-31b-mm-gpu0"))
    ms = sample_gen.models()
    assert [m["key"] for m in ms] == ["llama_swap_bas_gemma_4_31b_mm_gpu0",
                                      "llama_swap_bas_qwen4_35b_a3b_swift_mm_gpu0"]   # sorted by model id
    assert all(m["label"].startswith("llama-swap: ") for m in ms)
    assert "qwen3vl" not in {m["key"] for m in ms}


def test_collect_captions_reads_first_line_dedupes_and_skips_lyrics(tmp_path):
    (tmp_path / "a.txt").write_text("zwx, standing by a window\nsecond line ignored\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("zwx, sitting on a sofa\n", encoding="utf-8")
    (tmp_path / "c.txt").write_text("zwx, standing by a window\n", encoding="utf-8")
    (tmp_path / "song.lyrics.txt").write_text("la la la\n", encoding="utf-8")
    out = sample_gen._collect_captions(str(tmp_path))
    assert out == ["zwx, standing by a window", "zwx, sitting on a sofa"]


def test_collect_captions_samples_evenly_when_over_limit(tmp_path):
    for i in range(40):
        (tmp_path / f"{i:02d}.txt").write_text(f"zwx, scene {i}\n", encoding="utf-8")
    out = sample_gen._collect_captions(str(tmp_path), limit=10)
    assert len(out) == 10
    assert out[0] == "zwx, scene 0"


def test_parse_response_handles_json_fences_and_think_tags():
    raw = (
        "<think>planning</think>\n"
        "```json\n"
        '{"matched": ["zwx, walking in a park, soft daylight.", "zwx, leaning against a brick wall, overcast."], '
        '"wildcard": "A cinematic neon-lit cyberpunk alley at night with zwx glancing over her shoulder."}\n'
        "```"
    )
    matched, wildcard = sample_gen._parse_response(raw, 2)
    assert len(matched) == 2
    assert matched[0].startswith("zwx,")
    assert "cyberpunk" in wildcard


def test_parse_response_falls_back_to_plain_lines():
    raw = "1. zwx, first prompt\n2. zwx, second prompt\n3. A dramatic oil painting featuring zwx in a storm.\n"
    matched, wildcard = sample_gen._parse_response(raw, 2)
    assert matched == ["zwx, first prompt", "zwx, second prompt"]
    assert wildcard == "A dramatic oil painting featuring zwx in a storm."


def test_generate_errors_when_no_captions(tmp_path):
    with pytest.raises(ValueError, match="No caption files"):
        sample_gen.generate(str(tmp_path), count=3)


def test_generate_sends_captions_and_literal_trigger_and_returns_n_plus_1(tmp_path, monkeypatch):
    (tmp_path / "01.txt").write_text("Kate Upton, smiling in a blue sundress on a porch, soft daylight.\n", encoding="utf-8")
    (tmp_path / "02.txt").write_text("Kate Upton, sitting at a cafe table in a black sweater, window light.\n", encoding="utf-8")

    seen = []

    class _Resp:
        def __init__(self, payload):
            self._b = json.dumps(payload).encode("utf-8")

        def read(self):
            return self._b

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=0):
        body = json.loads(req.data.decode("utf-8"))
        seen.append((req.full_url, body))
        return _Resp({
            "choices": [{
                "message": {
                    "content": json.dumps({
                        "matched": [
                            "Kate Upton, standing in a white linen shirt by a garden gate, bright daylight.",
                            "Kate Upton, resting her chin on her hand in a green cardigan indoors, soft window light.",
                            "Kate Upton, leaning on a wooden railing in a denim jacket, overcast afternoon light.",
                        ],
                        "wildcard": "Inside a dimly lit 1950s jazz lounge, Kate Upton laughs beside a grand piano in warm tungsten spotlight.",
                    })
                }
            }]
        })

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    from fizgig import captioners
    monkeypatch.setattr(captioners, "_llama_swap_ids", lambda url: ("bas-qwen3.8-27b-quasar-mm-gpu0",))
    res = sample_gen.generate(
        str(tmp_path),
        count=3,
        model="llama-swap: bas-qwen3.8-27b-quasar-mm-gpu0",
        trigger="Kate Upton",
        extra="summer vibes",
    )
    assert len(res["prompts"]) == 4
    assert len(res["matched"]) == 3
    assert res["prompts"][-1] == res["wildcard"]
    assert res["sampled_captions"] == 2
    assert res["trigger"] == "Kate Upton"
    url, body = seen[0]
    assert url.endswith("/chat/completions")
    assert body["model"] == "bas-qwen3.8-27b-quasar-mm-gpu0"
    assert body["reasoning_effort"] == "none" and body["enable_thinking"] is False
    prompt_sent = body["messages"][0]["content"]
    assert "Kate Upton" in prompt_sent
    assert "blue sundress" in prompt_sent
    assert "summer vibes" in prompt_sent
    assert "Do NOT use placeholder tokens like {trigger}" in prompt_sent

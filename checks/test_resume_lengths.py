"""Resume takes a paused run's new training length, just like its new learning rate."""
from pathlib import Path

from fizgig.web import server


def test_resume_values_take_new_lengths_and_keep_other_settings():
    paused = {"MAX_TRAIN_EPOCHS": "10", "FAMILY_FT_ROTATIONS": "4",
              "LEARNING_RATE": "1e-4", "NETWORK_DIM": "32"}
    got = server._resume_values(paused, {"samples": {
        "MAX_TRAIN_EPOCHS": "20", "FAMILY_FT_ROTATIONS": "8", "LEARNING_RATE": "2e-4"}})
    assert got["MAX_TRAIN_EPOCHS"] == "20"
    assert got["FAMILY_FT_ROTATIONS"] == "8"
    assert got["LEARNING_RATE"] == "2e-4"
    assert got["NETWORK_DIM"] == "32"
    assert paused["MAX_TRAIN_EPOCHS"] == "10"       # the paused record is not mutated
    assert paused["FAMILY_FT_ROTATIONS"] == "4"


def test_browser_resume_payload_includes_both_length_controls():
    js = (Path(__file__).resolve().parents[1] / "src/fizgig/web/static/app.js").read_text(encoding="utf-8")
    keys = js.split("const RESUME_KEYS = [", 1)[1].split("];", 1)[0]
    assert '"MAX_TRAIN_EPOCHS"' in keys
    assert '"FAMILY_FT_ROTATIONS"' in keys
    assert '"GRADIENT_ACCUMULATION"' in keys


def test_resume_values_take_new_gradient_accumulation():
    paused = {"GRADIENT_ACCUMULATION": "4", "NETWORK_DIM": "32"}
    got = server._resume_values(paused, {"samples": {"GRADIENT_ACCUMULATION": "2"}})
    assert got["GRADIENT_ACCUMULATION"] == "2"     # the form's value, not the paused run's 4
    assert got["NETWORK_DIM"] == "32"

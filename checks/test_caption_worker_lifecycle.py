"""The caption worker's load / unload lifecycle stays one worker at a time.

A second start racing the first (a double-click, or the queue timer and the button together) used to spawn a
second worker that replaced the first in _st, so Unload ended only the second and the first's model stayed loaded
with nothing left to end it. And a worker's last lines, read after a replacement had spawned, could wake the new
worker's waiter and flip its state. These tests pin the spawn lock, the per-worker ready event and Unload's guard.
CPU only: the worker is a stand-in that prints READY, answers RUN with DONE and leaves on QUIT."""
import subprocess
import sys
import threading
import time

import pytest

from fizgig.web import captions

_FAKE = (
    "import sys\n"
    "print('READY', flush=True)\n"
    "for line in sys.stdin:\n"
    "    line = line.strip()\n"
    "    if line == 'QUIT':\n"
    "        break\n"
    "    if line.startswith('RUN '):\n"
    "        print('DONE', flush=True)\n"
)


def _wait(cond, s=5.0):
    end = time.time() + s
    while time.time() < end and not cond():
        time.sleep(0.02)
    return cond()


@pytest.fixture
def clean_st():
    saved = dict(captions._st)
    captions._on_end[0] = None
    yield
    with captions._lock:
        captions._st.clear()
        captions._st.update(saved)
    captions._on_end[0] = None


def _fake_popen(calls):
    def popen(cmd, prefs, stdin=False):
        calls.append(cmd)
        return subprocess.Popen([sys.executable, "-c", _FAKE], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                stdin=subprocess.PIPE if stdin else None, text=True, bufsize=1)
    return popen


def _start(folder, monkeypatch, tmp_path):
    monkeypatch.setattr(captions, "JOB_DIR", str(tmp_path / "jobs"))
    return captions.ai_captions({}, "", str(folder), "llama_swap_qwen38_27b", "", "Describe it.", 10, "", True,
                                False, photos=True)


def test_two_starts_at_once_spawn_one_worker(clean_st, tmp_path, monkeypatch):
    folder = tmp_path / "set"
    folder.mkdir()
    (folder / "a.jpg").write_bytes(b"x")
    calls = []
    monkeypatch.setattr(captions, "_popen", _fake_popen(calls))
    barrier = threading.Barrier(2)
    results, errors = [], []

    def go():
        barrier.wait()
        try:
            results.append(_start(folder, monkeypatch, tmp_path))
        except ValueError as e:
            errors.append(str(e))

    threads = [threading.Thread(target=go) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(calls) == 1                        # the second start reused the worker, not a second one
    assert results == [{"files": 1}]
    assert len(errors) == 1 and "already running" in errors[0]
    assert _wait(lambda: captions.status()["state"] == "loaded")     # the job ran and finished
    assert captions.unload() is True
    assert _wait(lambda: captions.status()["state"] == "idle")
    assert captions.unload() is False             # nothing left to end


class _GatedLines:
    """Yields the first line, holds on the gate, then the second: the replacement lands between them."""

    def __init__(self, lines, gate):
        self._lines, self._gate = lines, gate

    def __iter__(self):
        yield self._lines[0]
        self._gate.wait(5)
        yield self._lines[1]


class _FakeProc:
    pass


def test_a_dead_workers_last_lines_do_not_touch_the_new_worker(clean_st):
    old, new = _FakeProc(), _FakeProc()
    ev_old, ev_new = threading.Event(), threading.Event()
    gate = threading.Event()
    old.stdout = _GatedLines(["READY\n", "DONE\n"], gate)
    with captions._lock:
        captions._st.update(proc=old, key=("old",), state="loading", model="Old", ready=ev_old, job="")
    threading.Thread(target=captions._reader, args=(old,), daemon=True).start()
    assert _wait(ev_old.is_set)                   # READY read: state flips to loaded for the old worker
    with captions._lock:
        captions._st.update(proc=new, key=("new",), state="loading", model="New", ready=ev_new, job="captions")
    gate.set()                                    # the old worker's DONE arrives now, after the replacement
    time.sleep(0.2)
    with captions._lock:
        assert captions._st["proc"] is new
        assert captions._st["state"] == "loading"  # not flipped by the old DONE
        assert captions._st["job"] == "captions"
    assert not ev_new.is_set()                    # the new waiter's event was not woken by the old READY


def test_unload_while_running_ends_the_worker(clean_st):
    proc = subprocess.Popen([sys.executable, "-c", _FAKE], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            stdin=subprocess.PIPE, text=True, bufsize=1)
    try:
        with captions._lock:
            captions._st.update(proc=proc, key=("x",), state="running", model="Fake", job="captions",
                                ready=threading.Event())
        threading.Thread(target=captions._reader, args=(proc,), daemon=True).start()
        assert _wait(lambda: captions.status()["loaded"])
        assert captions.unload() is True
        assert proc.wait(timeout=5) is not None
        assert _wait(lambda: captions.status()["state"] == "idle")
    finally:
        if proc.poll() is None:
            proc.kill()

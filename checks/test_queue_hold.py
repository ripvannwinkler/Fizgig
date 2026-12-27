"""Hold queue armed before anything is added: the Training tab's Hold queue holds the queue even when it's empty,
so every run added waits until Start queue; a run ending while held leaves the queue held; dropping the hold starts
nothing; a plain hold (the run-ended reasons) still ignores an empty queue. CPU only: the run start is a stand-in."""
import pytest

from fizgig.web import queue


@pytest.fixture
def q(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, "_save", lambda: None)
    monkeypatch.setattr(queue, "schedule", lambda delay, starter: queue.start_next(starter))   # no 10 s timer
    queue._q.update(items=[], held=False, reason="", waiting="", for_pause=False, failed=[], timer=None)
    folder = tmp_path / "set"
    folder.mkdir()
    return str(folder)


def test_hold_arms_an_empty_queue(q):
    queue.hold("Held by you. Press Start queue to carry on.", force=True)
    assert queue.status()["held"]
    started = []

    def starter(item):
        started.append(item["lora"])
        return True, ""

    queue.add("klein", {}, q, "lora1", q)
    queue.start_next(starter)
    assert not started                                        # held: nothing starts, however it was armed
    assert [i["lora"] for i in queue.status()["items"]] == ["lora1"]


def test_release_runs_the_batch_in_order(q):
    queue.hold("Held by you. Press Start queue to carry on.", force=True)
    queue.add("klein", {}, q, "lora1", q)
    queue.add("klein", {}, q, "lora2", q)
    started = []

    def starter(item):
        started.append(item["lora"])
        return True, ""

    queue.release(starter)                                   # lora1 starts now...
    queue.on_run_ended("finished", "lora1", starter)         # ...and finishes: lora2 follows, as the timer would
    assert started == ["lora1", "lora2"]
    assert not queue.status()["items"]


def test_hold_while_a_run_trains_keeps_the_queue_held(q):
    queue.add("klein", {}, q, "lora1", q)
    started = []

    def starter(item):
        started.append(item["lora"])
        return True, ""

    queue.start_next(starter)                                 # lora1 goes, the queue empties
    assert started == ["lora1"]
    queue.hold("Held by you. Press Start queue to carry on.", force=True)
    queue.add("klein", {}, q, "lora2", q)
    queue.on_run_ended("finished", "lora1", starter)          # lora1's run ends: the queue looks on, held
    assert started == ["lora1"] and queue.status()["held"]   # lora2 waits
    queue.release(starter)
    assert started == ["lora1", "lora2"]


def test_unhold_drops_the_hold_without_starting(q):
    queue.hold("Held by you. Press Start queue to carry on.", force=True)
    queue.add("klein", {}, q, "lora1", q)
    started = []

    def starter(item):
        started.append(item["lora"])
        return True, ""

    queue.unhold()
    assert not queue.status()["held"]
    assert [i["lora"] for i in queue.status()["items"]] == ["lora1"]
    assert not started                                        # dropping the hold alone starts nothing


def test_plain_hold_still_ignores_an_empty_queue(q):
    queue.hold("You stopped the last run. Press Start queue to carry on with the next.")
    assert not queue.status()["held"]                         # the run-ended reasons keep their old meaning

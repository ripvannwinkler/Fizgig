"""The web console keeps a text selection while the log updates (followLog in app.js).

Runs followLog under node with a tiny stand-in DOM; skipped when node is missing.
"""
import json
import pathlib
import shutil
import subprocess

import pytest

APP = pathlib.Path(__file__).resolve().parents[1] / "src/fizgig/web/static/app.js"


def _source(name):
    s = APP.read_text(encoding="utf-8")
    a = s.index(f"function {name}(")
    depth, i = 0, s.index("{", a)
    while True:
        depth += {"{": 1, "}": -1}.get(s[i], 0)
        i += 1
        if depth == 0:
            return s[a:i]


HARNESS = r"""
class Text { constructor(v) { this.nodeType = 3; this.nodeValue = v; this.parent = null; }
  remove() { const k = this.parent.kids; k.splice(k.indexOf(this), 1); this.parent = null; } }
class Pre { constructor() { this.kids = []; this.scrollTop = 0; this.clientHeight = 100; this.handlers = {}; }
  get firstChild() { return this.kids[0] || null; } get lastChild() { return this.kids[this.kids.length - 1] || null; }
  get textContent() { return this.kids.map((n) => n.nodeValue).join(""); }
  set textContent(v) { this.kids.forEach((n) => { n.parent = null; }); this.kids = v ? [this.adopt(new Text(v))] : []; }
  get scrollHeight() { return 100 + this.textContent.length; }   // one line per character: long enough to scroll
  get scrollMax() { return Math.max(0, this.scrollHeight - this.clientHeight); }
  set scrollTop(v) { this._top = Math.min(Math.max(0, v), this.scrollMax); }   // as a browser clamps it
  get scrollTop() { return Math.min(this._top || 0, this.scrollMax); }
  addEventListener(t, f) { this.handlers[t] = f; }              // the log's own scroll handler
  adopt(n) { n.parent = this; return n; }
  append(n) { this.kids.push(this.adopt(n)); }
  insertBefore(n, ref) { this.kids.splice(this.kids.indexOf(ref), 0, this.adopt(n)); } }
const out = new Pre(); let picked = null; const listeners = {};
const document = { createTextNode: (v) => new Text(v), addEventListener: (t, f) => { listeners[t] = f; },
  querySelector: () => null };                                  // no .notebook-pane here: nothing to hold still
const window = { getSelection: () => picked && { isCollapsed: false, rangeCount: 1,
  containsNode: (n) => n === out ? picked.parent === out : n === picked }, scrollY: 0, scrollTo: () => {} };
const $ = () => out; const S = { logSince: 0 }; const TOKEN = "";
let src; class EventSource { constructor() { src = this; } close() {} }
const send = (l) => src.onmessage({ data: JSON.stringify(l), lastEventId: "" });
let timers = []; const setTimeout = (f) => { timers.push(f); }; const tick = () => { while (timers.length) timers.shift()(); };
%s
%s
followLog();
const r = {};
send("\u0000clear\n"); send("a\n"); send("b\n"); send("\rsteps 1"); send("\rsteps 2"); tick();
r.basic = out.textContent;
const firstA = out.kids[0]; picked = firstA;               // select an old line: updates carry on
send("\rsteps 3"); send("c\n"); tick();
r.oldSel = [out.textContent, out.kids[0] === firstA];
picked = out.lastChild;                                     // select the live line: updates wait
send("\rsteps 4"); send("\rsteps 5"); send("d\n"); tick();
r.held = out.textContent;
picked = null; listeners.selectionchange(); tick();                // selection gone: catch up in one go
r.caught = out.textContent;
send("\u0000clear\n"); for (let i = 0; i < 30; i++) send("x".repeat(9999) + "\n"); tick();
r.trimmed = out.textContent.length;
send("\u0000clear\n"); for (let i = 0; i < 5000; i++) send(i %% 2 ? "line " + i + "\n" : "\rbar " + i);
r.queued = timers.length; tick();                          // a new tab's backlog: one draw, not one per line
r.backlog = [out.kids.length, out.textContent.endsWith("line 4999\n")];
// a log follows its own end, and stops the moment you scroll back - its own scroll event is not yours
r.followed = out.scrollTop === out.scrollMax;
send("\u0000clear\n"); for (let i = 0; i < 5; i++) send("a".repeat(40) + "\n"); tick();
r.cleared = [out.scrollTop === out.scrollMax, out.scrollTop > 0];   // a fresh log lands at its newest line
out.scrollTop = 50; out.handlers.scroll();                           // you scroll back to read
for (let i = 0; i < 20; i++) send("y".repeat(40) + "\n"); tick();
r.heldBack = out.scrollTop;
out.scrollTop = out.scrollMax; out.handlers.scroll();                 // back at the end: following again
send("z\n"); tick();
r.resumed = out.scrollTop === out.scrollMax;
console.log(JSON.stringify(r));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_console_keeps_selection():
    js = HARNESS % (_source("selTouches") + "\nconst logStick = new WeakMap();\n" + _source("logWatch")
                    + "\n" + _source("stayPut") + "\n" + _source("logToEnd"), _source("followLog"))
    r = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert r["basic"] == "a\nb\nsteps 2"
    assert r["oldSel"] == ["a\nb\nsteps 3c\n", True]
    assert r["held"] == "a\nb\nsteps 3c\n"
    assert r["caught"] == "a\nb\nsteps 3c\nsteps 5d\n"
    assert 199000 <= r["trimmed"] <= 200000
    assert r["queued"] == 1
    assert r["backlog"] == [2, True]
    assert r["followed"] is True                              # the backlog replay lands at the end
    assert r["cleared"] == [True, True]                       # a new run's log starts at its end too
    assert r["heldBack"] == 50                                # scrolled back: the new lines wait for you
    assert r["resumed"] is True                               # at the end again: following again

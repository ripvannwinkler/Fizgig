"""Image Prep's Reload images button: the folder's counts (pictures, masks, prep summary) are fetched when a tab
opens, so pictures copied into the folder while the page sits there used to leave the old numbers on screen until a
full browser refresh. The button asks the server again; coming back to the page does the same on its own."""
import os


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def page_text(name):
    with open(os.path.join(ROOT, "src", "fizgig", "web", "static", name), encoding="utf-8") as f:
        return f.read()


def test_prep_has_a_reload_images_button():
    html = page_text("index.html")
    assert 'id="prepReload"' in html
    assert "↻ Reload images" in html
    js = page_text("app.js")
    assert '$("prepReload").addEventListener("click", reloadImages);' in js


def test_reload_asks_for_every_folder_readout():
    js = page_text("app.js")
    start = js.index("async function reloadImages()")
    block = js[start:js.index("\n}", start) + 2]
    for call in ("loadDatasets()", "prepSummary()", "maskInfo()", "lookPoll()"):
        assert call in block, f"stale after Reload images: {call}"
    assert 'btn.disabled = true' in block and 'btn.disabled = false' in block


def test_reload_relists_the_open_mask_editor():
    # maskInfo() re-lists the Edit masks editor only when the folder changes or wantList is set (a mask job
    # finishing sets it in pollPrep). A picture copied into the same folder never changed the folder, so
    # Reload images left the editor's list stale until a full page refresh.
    js = page_text("app.js")
    start = js.index("async function reloadImages()")
    block = js[start:js.index("\n}", start) + 2]
    assert "if (S.me) S.me.wantList = true;" in block
    assert block.index("S.me.wantList = true;") < block.index("await Promise.allSettled")
    # and the flag really does reach meOpen() through maskInfo()'s gate
    start = js.index("async function maskInfo()")
    gate = js[start:js.index("const r = await api(\"/api/masks/info", start)]
    assert "S.me.wantList" in gate and "meOpen()" in gate


def test_start_reload_invalidates_both_tabs_and_relists_edit_masks():
    # Your training data's Reload sits on Start, so the prep and captions tabs aren't open yet:
    # invalidate their read-once options and refresh the open Edit masks editor right away.
    js = page_text("app.js")
    assert '$("datasetsReload").addEventListener("click", reloadTrainingData);' in js
    start = js.index("async function reloadTrainingData()")
    block = js[start:js.index("\n}", start) + 2]
    assert "S.prep.opts = null" in block
    assert "S.cap.opts = null" in block
    assert "if (S.me) S.me.wantList = true" in block
    for call in ("loadDatasets()", "maskInfo()"):
        assert call in block
    assert block.index("S.me.wantList = true") < block.index("maskInfo()")


def test_edit_masks_reload_is_awaited_and_reconciles_a_missing_mask():
    js = page_text("app.js")
    assert "S.me.wantList = false; await meOpen();" in js
    start = js.index("async function meGo(")
    block = js[start:js.index("\n}", start) + 2]
    assert "let haveMask = false" in block
    assert "if (item) item.mask = haveMask" in block
    assert "$(\"meState\").textContent = haveMask ? \"\" : \"No mask yet: paint one with the Brush.\"" in block


def test_returning_to_the_page_refreshes_the_open_tab():
    js = page_text("app.js")
    assert 'document.addEventListener("visibilitychange", refreshOnReturn)' in js
    assert 'window.addEventListener("focus", refreshOnReturn)' in js
    assert 'if (name === "start" && was) loadDatasets();' in js
    start = js.index("const refreshOnReturn =")
    block = js[start:js.index("}, 300);", start)]
    assert 'tab === "prep"' in block and "reloadImages()" in block
    # a caption box being edited is not thrown away by an automatic reload
    assert '"captionsGrid").contains(document.activeElement)' in block

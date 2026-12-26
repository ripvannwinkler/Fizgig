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

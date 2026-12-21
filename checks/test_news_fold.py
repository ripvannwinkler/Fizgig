"""Start > News: its title folds the card away, and the browser keeps that choice. The card is a native <details>, so a
click, Enter and Space all work without a handler of their own, and the choice is written to localStorage (private
windows keep nothing, hence the try/catch). A check that only sees the markup catches the wiring going missing; the
fold itself was proven in a browser.
"""
import os
import re

STATIC = os.path.join(os.path.dirname(__file__), "..", "src", "fizgig", "web", "static")


def _js():
    return open(os.path.join(STATIC, "app.js"), encoding="utf-8").read()


def _html():
    return open(os.path.join(STATIC, "index.html"), encoding="utf-8").read()


def _css():
    return open(os.path.join(STATIC, "style.css"), encoding="utf-8").read()


def test_the_news_card_is_a_details_whose_title_is_its_summary():
    card = re.search(r"<details[^>]*id=\"newsCard\"[^>]*>(.*?)</details>", _html(), re.S)
    assert card is not None, "the News card is no longer a <details>"
    inner = card.group(1)
    summary = re.search(r"<summary[^>]*class=\"card-title\"[^>]*>News</summary>", inner)
    assert summary is not None, "the card's summary no longer carries the title \"News\""
    assert "<div class=\"card-content\" id=\"newsBody\">" in inner, "the items left the details, so the fold hides nothing"


def test_the_fold_is_read_and_written_in_local_storage():
    js = _js()
    assert 'const NEWS_SHUT = "fizgig.newsShut";' in js
    assert 'localStorage.getItem(NEWS_SHUT) === "1"' in js, "a folded card is not read back"
    assert 'localStorage.setItem(NEWS_SHUT, card.open ? "0" : "1")' in js, "the choice is not kept"
    assert "card.open = !shut;" in js, "the stored choice is not applied to the card"


def test_the_fold_is_attached_once_so_a_redraw_keeps_one_listener():
    js = _js()
    assert 'if (card.dataset.fold) return;' in js, "each schema reload would add another toggle listener"
    assert js.index("function newsFold()") < js.index("function newsCard()")
    assert "  newsFold();" in js, "newsCard() no longer folds the card"


def test_the_summary_hides_the_browser_marker_and_shows_its_own():
    css = _css()
    assert ".section-card.news-card > summary::-webkit-details-marker { display: none; }" in css
    assert '.section-card.news-card:not([open]) > summary::after { content: "\\25b8"; }' in css or \
        '.section-card.news-card:not([open]) > summary::after { content: "\u25b8"; }' in css, "no marker for a closed card"

"""Exercise the local and deployed listening desk, including playback."""

import argparse
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def check(browser, url, width, capture):
    tab = browser.new_page(viewport=dict(width=width, height=980))
    tab.set_default_timeout(12000)
    errors = []
    tab.on("pageerror", lambda e: errors.append(str(e)))
    tab.on(
        "response",
        lambda r: errors.append(str(r.status) + " " + r.url)
        if r.status >= 400
        else None,
    )
    tab.goto(url, timeout=45000)
    at = tab.locator

    def fits():
        assert tab.evaluate("document.documentElement.scrollWidth <= innerWidth")

    def clip(lang, ident):
        tab.wait_for_function(
            f'selected.lang === "{lang}" && selected.prompt === {ident} && audio.readyState >= 1'
        )
        assert str(ident) in at("#meta").inner_text()
        assert abs(tab.evaluate("audio.duration-seconds(selected)")) < 0.2
        fits()

    clip("uz", 1897)
    assert at("#list button").count() == 128
    assert at("#bars rect").count() == 160
    if width == 1380:
        if capture:
            tab.screenshot(path=str(capture), full_page=True)
        for name, source in [
            ("corpus.summary", "results"),
            ("longer", "results/extended"),
        ]:
            assert tab.evaluate(name) == json.loads(
                (ROOT / source / "summary.json").read_bytes()
            )
        observed = tab.evaluate("""() => corpus.rows.map(r=>{
          const parts=names=>names.map(m=>textOutput(r,m).querySelector('p').textContent);
          return [r.prompt,r.lang,...parts(['auto','supplied']),reduction(r),peaks[key(r)].length];
        })""")
        transcripts = [
            json.loads(line)
            for line in (ROOT / "results/predictions.jsonl").read_bytes().splitlines()
        ]
        expected = {(x["prompt"], x["lang"]): x for x in transcripts}
        assert len(observed) == len(expected) == 256
        for prompt, lang, a, b, d, n in observed:
            row = expected[prompt, lang]
            assert [a, b, n] == [
                row["auto"] or "Empty transcript",
                row["supplied"] or "Empty transcript",
                160,
            ]
        assert sum(r[4] for r in observed if r[1] == "uz") == -35
    at("#play").click()
    tab.wait_for_function("!audio.paused && audio.currentTime>0.1")
    at("#play").click()
    assert tab.evaluate("audio.paused")
    at("#speed").select_option("0.75")
    at("#seek").press("End")
    tab.wait_for_function("audio.currentTime>9")
    at("#diff").click()
    assert at("#compare ins").count() > 0 and at("#compare del").count() > 0
    at("#en").click()
    clip("en", 1897)
    assert tab.evaluate("audio.paused && audio.playbackRate===0.75")
    assert "same language" in at("#effect").inner_text().lower()
    at("#query").fill("feathers")
    at("#list button").filter(has_text="#1750").click()
    clip("en", 1750)
    at("#uz").click()
    clip("uz", 1750)
    at("#plain").click()
    at("#filter").select_option("cap")
    assert 48 <= at("#list button").count() <= 70
    at("#next").click()
    at(".pill").first.wait_for()
    fits()
    at("#query").fill("no-such-prompt")
    assert at("#next").is_disabled()
    at("#list button").click()
    assert at("#list button").count() == 128
    previous = tab.url
    at("#findings").click()
    at("#report").wait_for()
    fits()
    assert "109.50%" in at("#summary").inner_text()
    assert "46.39%" in at("#summary").inner_text()
    at("#extended").click()
    assert "121.95%" in at("#summary").inner_text()
    at("#back").click()
    at("#player").wait_for()
    assert tab.url == previous
    tab.reload(timeout=45000)
    tab.wait_for_function("audio.readyState>=1")
    assert tab.evaluate("link(selected)===location.hash")
    fits()
    assert not errors, errors
    tab.close()
    print("Passed", width)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default=(ROOT / "docs/index.html").as_uri())
    p.add_argument("--capture", type=Path)
    args = p.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for width in (1380, 820, 390, 320):
            check(browser, args.url, width, args.capture)
        browser.close()

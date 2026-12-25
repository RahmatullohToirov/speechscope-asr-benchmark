"""Exercise the local and deployed listening desk, including playback."""

import argparse
import csv
from tempfile import TemporaryDirectory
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
    assert at(".brand").inner_text().strip() == "SpeechScope"
    assert tab.title() == "SpeechScope — Multilingual ASR Benchmark"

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
    assert at("#list button").count() == 345
    assert at("#bars rect").count() == 160
    if width == 1380:
        if capture:
            tab.screenshot(path=str(capture), full_page=True)
        for variable, source, collection in [
            ("corpus", "results", "corpus.rows"),
            ("longer", "results/extended", "longRows"),
        ]:
            groups = json.loads((ROOT / source / "stages.json").read_bytes())
            groups["all"] = json.loads((ROOT / source / "summary.json").read_bytes())
            assert tab.evaluate(variable + ".groups") == groups
            observed = tab.evaluate(
                """useLong=>(useLong?longRows:corpus.rows).map(r=>{
                const parts=['auto','supplied'].map(m=>textOutput(r,m).querySelector('p').textContent);
                return [r.prompt,r.lang,...parts,reduction(r),charReduction(r),peaks[key(r)].length];
            })""",
                collection == "longRows",
            )
            expected = {
                (r["prompt"], r["lang"]): r
                for r in (
                    json.loads(line)
                    for line in (ROOT / source / "predictions.jsonl")
                    .read_bytes()
                    .splitlines()
                )
            }
            assert len(observed) == len(expected) == 690
            for prompt, lang, a, b, d, c, n in observed:
                row = expected[prompt, lang]
                assert [a, b, n] == [
                    row["auto"] or "Empty transcript",
                    row["supplied"] or "Empty transcript",
                    160,
                ]
            for lang in ("uz", "en"):
                totals = groups["all"][lang]["strict"]
                for i, metric in [(4, "errors"), (5, "char_errors")]:
                    assert (
                        sum(r[i] for r in observed if r[1] == lang)
                        == totals["auto"][metric] - totals["supplied"][metric]
                    )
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
    assert at("#list button").count() == tab.evaluate("corpus.groups.all.uz.capped_any")
    at("#next").click()
    at(".pill").first.wait_for()
    fits()
    at("#query").fill("no-such-prompt")
    assert at("#next").is_disabled()
    at("#list button").click()
    assert at("#list button").count() == 345
    at("#limit").select_option("224")
    tab.wait_for_function(
        "extended && location.hash.endsWith('/224') && selected===longRows.find(r=>link(r)===location.hash)"
    )
    assert at("#limit").input_value() == "224"
    at("#limit").select_option("128")
    tab.wait_for_function("!location.hash.endsWith('/224') && !extended")
    previous = tab.url
    at("#findings").click()
    at("#report").wait_for()
    fits()
    at("#stage").select_option("pilot")
    assert "109.50%" in at("#summary").inner_text()
    assert "46.39%" in at("#summary").inner_text()
    at("#extended").click()
    assert "121.95%" in at("#summary").inner_text()
    at("#stage").select_option("additional")
    assert sum(map(int, at("#matrix button").all_inner_texts())) == 217
    assert "217" in at("#summary").inner_text()
    assert at("#experimentSize").text_content() == "434 clips"
    at(".intervals summary").click()
    tab.wait_for_function(
        "document.querySelector('#intervals').naturalWidth === 1040 && document.querySelector('#intervals').currentSrc.endsWith('intervals-224.svg')"
    )
    assert "217 recordings" in at("#intervals").get_attribute("alt")
    fits()
    at(".intervals summary").click()
    fits()
    if width == 1380:
        with tab.expect_download() as info:
            at("#download").click()
        with TemporaryDirectory() as tmp:
            assert info.value.suggested_filename == "speechscope-additional-224.csv"
            dest = Path(tmp) / "data.csv"
            info.value.save_as(dest)
            with dest.open(encoding="utf-8") as f:
                data = list(csv.DictReader(f))
            assert len(data) == 217 * 4
            assert {r["stage"] for r in data} == {"additional"}
            assert {r["limit"] for r in data} == {"224"}
            with (ROOT / "results/extended/clips.tsv").open(encoding="utf-8") as f:
                expected = {
                    (row["prompt"], row["lang"], row["mode"]): row
                    for row in csv.DictReader(f, delimiter="\t")
                    if row["stage"] == "additional"
                }
            assert len(expected) == len(data)
            for r in data:
                e = expected.pop((r["prompt"], r["language"], r["mode"]))
                for field in (
                    "words",
                    "substitutions",
                    "deletions",
                    "insertions",
                    "detected",
                    "capped",
                ):
                    assert r[field] == e[field]
                assert r["character_errors"] == e["char_errors"]
                assert r["characters"] == e["chars"]
    at("#back").click()
    at("#player").wait_for()
    assert tab.url == previous
    tab.reload(timeout=45000)
    tab.wait_for_function("audio.readyState>=1")
    assert tab.evaluate("link(selected)===location.hash")
    fits()
    at("#findings").click()
    at("#stage").select_option("additional")
    at("#extended").click()
    target = at("#matrix .cross:enabled").first
    total = int(target.inner_text())
    target.click()
    at("#player").wait_for()
    assert at("#list button").count() == total
    assert at("#limit").input_value() == "224"
    assert at("#subset").input_value() == "additional"
    assert tab.evaluate(
        "selected.stage==='additional' && reduction(selected)*charReduction(selected)<0"
    )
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

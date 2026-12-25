"use strict";
const $ = (id) => document.getElementById(id);
const audio = $("audio");
const languages = {
  uz: "Uzbek",
  en: "English",
  fa: "Persian",
  az: "Azerbaijani",
  ar: "Arabic",
  hy: "Armenian",
  kk: "Kazakh",
  ka: "Georgian",
  ro: "Romanian",
  ps: "Pashto",
  lt: "Lithuanian",
  am: "Amharic",
  mn: "Mongolian",
};
const names = { auto: "Auto", supplied: "Supplied" };
const link = (r) => "#" + r.lang + "/" + r.prompt;
const key = (r) => r.lang + "-" + r.prompt;
const seconds = (r) => r.samples / 16000;
const edits = (path) => path.filter(([op]) => op !== "=").length;
const reduction = (r) => edits(r.auto_path) - edits(r.supplied_path);
const rate = (n) => n.toFixed(2) + "%";
const stamp = (n) => Math.floor(n / 60) + ":" + String(Math.floor(n % 60)).padStart(2, "0");
function node(tag, text, css) {
  const x = document.createElement(tag);
  if (text !== undefined) x.textContent = text;
  if (css) x.className = css;
  return x;
}
function pressed(id, selected) {
  $(id).setAttribute("aria-pressed", String(selected));
}
let selected = corpus.rows.find((r) => r.lang === "uz" && r.prompt === 1897);
let filtered = [],
  showEdits = false;
function matches(r) {
  const q = $("query")
    .value.trim()
    .toLowerCase()
    .replace(/[ʻ‘’ʼ]/g, "'");
  if (
    r.lang !== selected.lang ||
    !(r.prompt + " " + r.reference.toLowerCase().replace(/[ʻ‘’ʼ]/g, "'")).includes(q)
  )
    return false;
  const d = reduction(r);
  switch ($("filter").value) {
    case "fewer":
      return d > 0;
    case "same":
      return d === 0;
    case "more":
      return d < 0;
    case "cap":
      return r.auto_capped || r.supplied_capped;
    case "miss":
      return r.detected !== r.lang;
    default:
      return true;
  }
}
function clearFilters() {
  $("query").value = "";
  $("filter").value = "all";
}
function listing(reveal = false) {
  const list = $("list");
  const oldTop = list.scrollTop;
  filtered = corpus.rows.filter(matches).sort((a, b) => a.prompt - b.prompt);
  $("count").textContent = filtered.length + " / " + corpus.summary[selected.lang].clips;
  list.replaceChildren();
  let current;
  for (const r of filtered) {
    const item = node("button");
    const heading = node("span", undefined, "row mono");
    heading.append(node("span", "#" + r.prompt), node("span", stamp(seconds(r))));
    item.append(heading, node("span", r.reference, "name"));
    item.lang = r.lang;
    if (selected === r) {
      item.setAttribute("aria-current", "true");
      current = item;
    }
    item.onclick = () => {
      if (selected !== r) location.hash = link(r);
      if (innerWidth <= 730) $("player").scrollIntoView({ block: "start" });
    };
    list.append(item);
  }
  list.scrollTop = reveal ? oldTop : 0;
  if (!filtered.length) {
    const clear = node("button", "Clear filters");
    clear.onclick = () => {
      clearFilters();
      listing(true);
    };
    list.append(node("p", "No matching recordings."), clear);
  }
  if (
    reveal &&
    current &&
    (current.offsetTop < list.scrollTop ||
      current.offsetTop + current.offsetHeight > list.scrollTop + list.clientHeight)
  ) {
    list.scrollTop = current.offsetTop - (list.clientHeight - current.offsetHeight) / 2;
  }
  $("prev").disabled = $("next").disabled =
    filtered.length === 0 || (filtered.length === 1 && filtered[0] === selected);
}
function step(d) {
  const i = filtered.indexOf(selected);
  if (!filtered.length) return;
  const next =
    i < 0 ? (d === 1 ? 0 : filtered.length - 1) : (i + d + filtered.length) % filtered.length;
  location.hash = link(filtered[next]);
}
function textOutput(r, mode) {
  const block = node("section", undefined, "output"),
    head = node("div", undefined, "row");
  const title = node("h3", names[mode]);
  const language = mode === "auto" ? r.detected : r.lang;
  title.append(node("span", languages[language] || language, "mono"));
  if (r[mode + "_capped"]) title.append(node("span", "128-token limit", "pill"));
  const path = r[mode + "_path"],
    n = edits(path),
    count = path.filter(([op]) => op !== "I").length;
  const tally = node(
    "span",
    n + " edit" + (n === 1 ? "" : "s") + " / " + count + " words",
    "mono",
  );
  head.append(title, tally);
  const p = node("p");
  p.dir = "auto";
  if (showEdits) {
    p.dir = "ltr";
    for (const [op, a, b] of path) {
      if (op === "=") p.append(node("bdi", a));
      if (op === "S" || op === "D") {
        const old = node("del");
        old.append(node("bdi", a));
        p.append(old);
      }
      if (op === "S") p.append(" ");
      if (op === "S" || op === "I") {
        const fresh = node("ins");
        fresh.append(node("bdi", b));
        p.append(fresh);
      }
      p.append(" ");
    }
  } else p.textContent = r[mode] || "Empty transcript";
  block.append(head, p);
  return block;
}
function compare() {
  const r = selected;
  $("original").textContent = r.reference;
  $("original").lang = r.lang;
  $("compare").replaceChildren(textOutput(r, "auto"), textOutput(r, "supplied"));
  $("legend").hidden = !showEdits;
  pressed("plain", !showEdits);
  pressed("diff", showEdits);
  const d = reduction(r);
  $("effect").textContent =
    d === 0
      ? r.lang === r.detected
        ? "Same language token. One shared transcript."
        : "Same number of word edits."
      : "Supplied language · " +
        Math.abs(d) +
        (d > 0 ? " fewer" : " more") +
        " word edit" +
        (Math.abs(d) === 1 ? "" : "s");
}
function progress(t) {
  const end = seconds(selected);
  $("elapsed").textContent = stamp(t);
  $("seek").value = t;
  for (const [i, bar] of Array.from($("bars").children).entries())
    bar.classList.toggle("past", i < (160 * t) / end);
}
function playState() {
  $("play").setAttribute("aria-label", audio.paused ? "Play recording" : "Pause recording");
  $("play").classList.toggle("on", !audio.paused);
}
function render() {
  $("meta").textContent = languages[selected.lang] + " / #" + selected.prompt;
  $("share").textContent = "Copy link";
  $("notice").textContent = "";
  for (const lang of ["uz", "en"]) pressed(lang, lang === selected.lang);
  $("length").textContent = stamp(seconds(selected));
  $("seek").max = seconds(selected);
  const id = key(selected);
  audio.src = "audio/" + id + ".mp3";
  audio.defaultPlaybackRate = audio.playbackRate = Number($("speed").value);
  $("bars").replaceChildren();
  peaks[id].forEach((v, i) => {
    const el = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    const h = Math.max(3, v);
    for (const [attr, value] of Object.entries({
      x: i * 5,
      y: (112 - h) / 2,
      width: 3,
      height: h,
      rx: 1.4,
      fill: "currentColor",
    }))
      el.setAttribute(attr, value);
    $("bars").append(el);
  });
  playState();
  progress(0);
  compare();
  listing(true);
  $("listen").href = $("back").href = link(selected);
}
function route() {
  audio.pause();
  const report = location.hash === "#results";
  $("studio").hidden = report;
  $("report").hidden = !report;
  for (const id of ["findings", "listen"]) {
    if ((id === "findings") === report) $(id).setAttribute("aria-current", "page");
    else $(id).removeAttribute("aria-current");
  }
  if (report) {
    window.scrollTo(0, 0);
    return;
  }
  const target = corpus.rows.find((r) => link(r) === location.hash);
  if (target && !matches(target)) clearFilters();
  selected = target || selected;
  render();
}
function findings(extended = false) {
  $("summary").replaceChildren();
  const cap = extended ? 224 : 128;
  pressed("extended", extended);
  pressed("primary", !extended);
  $("condition").textContent = extended
    ? "Sensitivity check · Same recordings, more room for repetition."
    : "Main run · All listening examples use this limit.";
  for (const lang of ["uz", "en"]) {
    const s = (extended ? longer : corpus.summary)[lang],
      panel = node("article", undefined, "panel");
    panel.append(
      node("h2", languages[lang]),
      node("p", s.correct_language + " of " + s.clips + " language tags matched the dataset."),
    );
    for (const metric of ["wer", "cer"]) {
      panel.append(node("h3", metric === "wer" ? "Word error rate" : "Character error rate"));
      const ceiling = metric === "wer" ? 130 : 100;
      for (const mode of ["auto", "supplied"]) {
        const c = s.strict[mode];
        const value =
          metric === "wer" ? (100 * c.errors) / c.words : (100 * c.char_errors) / c.chars;
        const rail = node("div", undefined, "rail " + mode),
          track = node("div", undefined, "track"),
          bar = node("span");
        bar.style.width = (100 * value) / ceiling + "%";
        track.append(bar);
        rail.append(node("span", names[mode]), track, node("strong", rate(value)));
        panel.append(rail);
      }
    }
    panel.append(
      node(
        "p",
        lang === "uz"
          ? "Word error rose by " +
              Math.abs(s.reduction_pp).toFixed(2) +
              " points. The paired 95% interval for the reduction runs from " +
              s.interval_pp[0].toFixed(2) +
              " to " +
              (s.interval_pp[1] > 0 ? "+" : "") +
              s.interval_pp[1].toFixed(2) +
              ". The word-level result is inconclusive."
          : "The detected token was English every time. Both conditions therefore use the same transcript on each clip.",
        "note",
      ),
    );
    panel.append(
      node(
        "p",
        cap + "-token limit reached · Auto " + s.capped.auto + " / Supplied " + s.capped.supplied,
      ),
    );
    $("summary").append(panel);
  }
}
for (const lang of ["uz", "en"])
  $(lang).onclick = () => {
    clearFilters();
    if (lang === selected.lang) listing(true);
    else location.hash = "#" + lang + "/" + selected.prompt;
  };
$("query").oninput = () => listing();
$("filter").onchange = () => listing();
$("prev").onclick = () => step(-1);
$("next").onclick = () => step(1);
$("plain").onclick = () => {
  showEdits = false;
  compare();
};
$("diff").onclick = () => {
  showEdits = true;
  compare();
};
$("speed").onchange = () => (audio.playbackRate = Number($("speed").value));
$("seek").oninput = () => {
  const t = Number($("seek").value);
  audio.currentTime = t;
  progress(t);
};
$("play").onclick = async () => {
  if (!audio.paused) {
    audio.pause();
    return;
  }
  try {
    await audio.play();
  } catch (e) {
    if (e.name !== "AbortError") $("notice").textContent = "Playback unavailable.";
  }
};
audio.onplay = audio.onpause = playState;
audio.ontimeupdate = () => progress(audio.currentTime);
audio.onerror = () => {
  $("notice").textContent = "Audio unavailable.";
};
$("share").onclick = async () => {
  const url = location.href.split("#")[0] + link(selected);
  try {
    await navigator.clipboard.writeText(url);
    $("share").textContent = "Copied";
  } catch {
    window.prompt("Copy this link", url);
  }
};
window.addEventListener("hashchange", route);
$("primary").onclick = () => findings(false);
$("extended").onclick = () => findings(true);
findings();
route();

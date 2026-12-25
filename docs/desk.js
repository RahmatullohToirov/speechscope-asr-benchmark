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
let extended = false,
  cases = corpus.rows;
const link = (r) => "#" + r.lang + "/" + r.prompt + (extended ? "/224" : "");
const key = (r) => r.lang + "-" + r.prompt;
const seconds = (r) => r.samples / 16000;
const edits = (path) => path.filter(([op]) => op !== "=").length;
const reduction = (r) => edits(r.auto_path) - edits(r.supplied_path);
const longMap = new Map(longer.rows.map((r) => [key(r), r]));
const longRows = corpus.rows.map((r) => ({ ...r, ...longMap.get(key(r)) }));
const charReduction = (r) => r.auto_char_errors - r.supplied_char_errors;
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
    !inSet(r, $("subset").value) ||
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
    case "opposite":
      return d * charReduction(r) < 0;
    case "cap":
      return r.auto_capped || r.supplied_capped;
    case "miss":
      return r.detected !== r.lang;
    default:
      return (
        $("filter").value === "all" ||
        $("filter").value === crossKey(side(d), side(charReduction(r)))
      );
  }
}
function clearFilters() {
  $("query").value = "";
  $("subset").value = "all";
  $("filter").value = "all";
}
function listing(reveal = false) {
  updateLinks();
  const list = $("list");
  const oldTop = list.scrollTop;
  filtered = cases.filter(matches).sort((a, b) => a.prompt - b.prompt);
  $("count").textContent =
    filtered.length + " / " + corpus.groups[$("subset").value][selected.lang].clips;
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
  title.append(
    node(
      "span",
      languages[language] ||
        new Intl.DisplayNames(["en"], { type: "language" }).of(language) ||
        language,
      "mono",
    ),
  );
  if (r[mode + "_capped"])
    title.append(node("span", (extended ? "224" : "128") + "-token limit", "pill"));
  const path = r[mode + "_path"],
    n = edits(path),
    count = path.filter(([op]) => op !== "I").length;
  const tally = node(
    "span",
    n +
      " edit" +
      (n === 1 ? "" : "s") +
      " / " +
      count +
      " words · " +
      r[mode + "_char_errors"] +
      " / " +
      r.chars +
      " chars",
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
  function delta(n, unit) {
    if (n === 0) return "same " + unit + " edits";
    return (
      Math.abs(n) +
      (n > 0 ? " fewer " : " more ") +
      unit +
      " edit" +
      (Math.abs(n) === 1 ? "" : "s")
    );
  }
  $("effect").textContent =
    r.lang === r.detected
      ? "Same language token. One shared transcript."
      : "Supplied · " +
        delta(reduction(r), "word") +
        " · " +
        delta(charReduction(r), "character");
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
  $("meta").textContent =
    languages[selected.lang] +
    " / #" +
    selected.prompt +
    " · " +
    (selected.stage === "pilot" ? "Original" : "Additional");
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
  updateLinks();
}
const stages = ["all", "pilot", "additional"];
const directions = ["fewer", "same", "more"];
const side = (d) => (d > 0 ? "fewer" : d < 0 ? "more" : "same");
const crossKey = (w, c) => w + "-" + c;
for (const w of directions)
  for (const c of directions) {
    $("filter").add(new Option("Words " + w + " · Characters " + c, crossKey(w, c)));
  }
function setLimit(cap) {
  extended = cap === "224";
  $("limit").value = extended ? "224" : "128";
  cases = extended ? longRows : corpus.rows;
}
function resultsLink(stage, limit) {
  return "#results/" + stage + "/" + limit;
}
function updateLinks() {
  $("listen").href = $("back").href = link(selected);
  $("seeResults").href = $("findings").href = resultsLink($("subset").value, $("limit").value);
}
function setReport() {
  const stage = $("stage").value;
  history.replaceState(null, "", resultsLink(stage, extended ? "224" : "128"));
  findings();
}
function route() {
  const [tab, id, cap] = location.hash.slice(1).split("/");
  const report = tab === "results";
  $("studio").hidden = report;
  $("report").hidden = !report;
  for (const name of ["findings", "listen"]) {
    if ((name === "findings") === report) $(name).setAttribute("aria-current", "page");
    else $(name).removeAttribute("aria-current");
  }
  if (report) {
    audio.pause();
    $("stage").value = stages.includes(id) ? id : "all";
    extended = cap === "224";
    findings();
    window.scrollTo(0, 0);
    return;
  }
  setLimit(cap);
  const target =
    cases.find((r) => r.lang === tab && String(r.prompt) === id) ||
    cases.find((r) => r.lang === "uz" && r.prompt === 1897);
  const sameAudio = audio.hasAttribute("src") && key(target) === key(selected);
  selected = target;
  if (!matches(target)) {
    const keep = $("subset").value === target.stage;
    clearFilters();
    if (keep) $("subset").value = target.stage;
  }
  if (sameAudio) {
    compare();
    listing(true);
    updateLinks();
    $("share").textContent = "Copy link";
  } else {
    audio.pause();
    render();
  }
}
function inspect(w, c) {
  setLimit(extended ? "224" : "128");
  clearFilters();
  $("filter").value = crossKey(w, c);
  $("subset").value = $("stage").value;
  const target = cases.find(
    (r) => r.lang === "uz" && inSet(r, $("subset").value) && matchesCell(r, w, c),
  );
  location.hash = link(target);
  window.scrollTo(0, 0);
}
const inSet = (r, stage) => stage === "all" || r.stage === stage;
const matchesCell = (r, w, c) => side(reduction(r)) === w && side(charReduction(r)) === c;
function matrix(stats) {
  const root = $("matrix");
  root.replaceChildren();
  const row = node("tr");
  for (const label of ["Words ↓", "Fewer", "Same", "More"]) row.append(node("th", label));
  const header = node("thead"),
    body = node("tbody");
  header.append(row);
  for (const w of directions) {
    const tr = node("tr");
    tr.append(node("th", w[0].toUpperCase() + w.slice(1)));
    for (const c of directions) {
      const cell = node("td"),
        n = stats.word_by_character[w][c];
      const cross = (w === "fewer" && c === "more") || (w === "more" && c === "fewer");
      const button = node("button", String(n), cross ? "cross" : "");
      button.setAttribute(
        "aria-label",
        w + " word edits and " + c + " character edits, " + n + " clips",
      );
      button.disabled = !n;
      button.onclick = () => inspect(w, c);
      cell.append(button);
      tr.append(cell);
    }
    body.append(tr);
  }
  root.append(node("caption", "Character edits →"), header, body);
  const a = stats.word_by_character;
  $("opposites").textContent =
    a.fewer.more +
    a.more.fewer +
    " of " +
    stats.clips +
    " recordings moved in opposite directions. Ties are counted separately.";
}
function download() {
  const group = $("stage").value,
    limit = extended ? 224 : 128;
  const text = [
    "prompt,language,stage,limit,detected,mode,words,substitutions,deletions,insertions,characters,character_errors,capped",
  ];
  for (const r of extended ? longRows : corpus.rows) {
    if (!inSet(r, group)) continue;
    for (const mode of Object.keys(names)) {
      const path = r[mode + "_path"];
      const n = (op) => path.filter((x) => x[0] === op).length;
      text.push(
        [
          r.prompt,
          r.lang,
          r.stage,
          limit,
          r.detected,
          mode,
          path.length - n("I"),
          n("S"),
          n("D"),
          n("I"),
          r.chars,
          r[mode + "_char_errors"],
          Number(r[mode + "_capped"]),
        ].join(","),
      );
    }
  }
  const a = node("a");
  a.href = URL.createObjectURL(
    new Blob([text.join("\r\n") + "\r\n"], { type: "text/csv;charset=utf-8" }),
  );
  a.download = "speechscope-" + group + "-" + limit + ".csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
const signed = (value) => (value > 0 ? "+" : "") + value.toFixed(3);
function findings() {
  const stage = $("stage").value;
  const data = (extended ? longer : corpus).groups[stage];
  $("summary").replaceChildren();
  const cap = extended ? 224 : 128;
  $("experimentSize").textContent = data.uz.clips + data.en.clips + " clips";
  $("intervalLink").href = $("intervals").src = "intervals-" + cap + ".svg";
  $("intervals").alt = ["pilot", "additional", "all"]
    .map((stage) => {
      const g = (extended ? longer : corpus).groups[stage].uz;
      return (
        g.clips +
        " recordings, word error reduction " +
        signed(g.reduction_pp) +
        " points, character error reduction " +
        signed(g.char_reduction_pp) +
        " points."
      );
    })
    .join(" ");
  pressed("extended", extended);
  pressed("primary", !extended);
  $("condition").textContent =
    (extended ? "Sensitivity check" : "Main run") + " · Positive reductions mean fewer errors.";
  for (const lang of ["uz", "en"]) {
    const s = data[lang],
      panel = node("article", undefined, "panel");
    panel.append(
      node("h2", languages[lang]),
      node("p", s.correct_language + " of " + s.clips + " language tags matched the dataset."),
    );
    for (const metric of ["wer", "cer"]) {
      panel.append(node("h3", metric === "wer" ? "Word error rate" : "Character error rate"));
      const ceiling = metric === "wer" ? 150 : 110;
      for (const mode of ["auto", "supplied"]) {
        const counts = s.strict[mode];
        const value =
          metric === "wer"
            ? (100 * counts.errors) / counts.words
            : (100 * counts.char_errors) / counts.chars;
        const rail = node("div", undefined, "rail " + mode),
          track = node("div", undefined, "track"),
          bar = node("span");
        bar.style.width = (100 * value) / ceiling + "%";
        track.append(bar);
        rail.append(node("span", names[mode]), track, node("strong", rate(value)));
        panel.append(rail);
      }
      const k = metric === "wer" ? "" : "char_";
      const [lo, hi] = s[k + "interval_pp"];
      panel.append(
        node(
          "p",
          "Reduction " +
            signed(s[k + "reduction_pp"]) +
            " points · 95% interval " +
            signed(lo) +
            " to " +
            signed(hi),
          "uncertainty",
        ),
      );
    }
    panel.append(
      node(
        "p",
        cap + "-token limit reached · Auto " + s.capped.auto + " / Supplied " + s.capped.supplied,
        "note",
      ),
    );
    $("summary").append(panel);
  }
  matrix(data.uz);
}
for (const lang of ["uz", "en"])
  $(lang).onclick = () => {
    const keep = $("subset").value;
    clearFilters();
    $("subset").value = keep;
    if (lang === selected.lang) listing(true);
    else location.hash = link({ lang, prompt: selected.prompt });
  };
$("limit").onchange = () => {
  extended = $("limit").value === "224";
  location.hash = link(selected);
};
function selectFilter() {
  listing();
  if (filtered.length && !filtered.includes(selected)) location.hash = link(filtered[0]);
}
$("subset").onchange = selectFilter;
$("query").oninput = () => listing();
$("filter").onchange = selectFilter;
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
$("primary").onclick = () => {
  extended = false;
  setReport();
};
$("extended").onclick = () => {
  extended = true;
  setReport();
};
$("stage").onchange = setReport;
$("download").onclick = download;
route();

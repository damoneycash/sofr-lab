import { familyOf, fieldOf, has, labelOf, lang, rich, t, textOf } from "./i18n.js";
import { h, s, num, rate, fcst, pval, bp, sbp, pct, share, int, bn, dash, dayLong, dayMid, day, weekday, stamp, stampNY, hourNY, hourHere, sameClock, ago, api, ApiError, errorText, icon, state, segmented, table, SENSES, senseIcon, senseAt } from "./lib.js";
import { timeChart, gauge, interval, gainDots, errorBars, contributions } from "./charts.js";
import { unitOf, PART_UNITS } from "./labels.js";

// Choix du visiteur sur la page en cours : gardés quand la langue change, oubliés quand on change de page.
const fresh = () => ({ home: { days: 63, method: null }, methods: { fam: "", sort: "rank", only: false }, journal: { method: "" }, lab: { cfg: null, promise: null, result: null, error: null } });
let ui = fresh();
export const reset = () => { ui = fresh(); };

const head = (title, text, right) => h("div", { class: "head" }, h("div", {}, h("h2", {}, title), text && h("p", {}, text)), right);
const empty = (title, text) => h("div", { class: "empty" }, h("h3", {}, title), h("p", {}, text));
const alertBox = (text, bad) => h("div", { class: "alert" + (bad ? " is-bad" : ""), role: "status" }, text);
const link = m => h("a", { class: "name", href: `#/methodes/${encodeURIComponent(m.name)}` }, labelOf(m));
const line = (text, cls = "") => h("span", { class: "small " + cls, style: "display:block" }, text);
const cap = x => x ? x[0].toUpperCase() + x.slice(1) : "";
const named = (key, fallback) => has(key) ? t(key) : fallback;
const both = iso => sameClock(iso) ? t("time.ny", { hour: hourNY(iso) }) : t("time.both", { ny: hourNY(iso), here: hourHere(iso) });
const win = k => named("win." + k, k);
const spanText = ([a, b]) => b > "2090" ? t("win.since", { from: day(a) }) : t("win.span", { from: day(a), to: day(b) });
const windowBands = (W, dates) => Object.entries(W).map(([k, [from, to]]) => ({ from, to: to > "2090" ? dates.at(-1) : to, name: win(k), shade: k === "test" }));
const gain = x => x?.mae != null && x.mae_anchor ? 100 * (1 - x.mae / x.mae_anchor) : null;
const loader = (el, promise, build) => promise.then(d => el.replaceChildren(...[build(d)].flat().filter(Boolean))).catch(e => el.replaceChildren(empty(t("app.cannot_show"), errorText(e))));
const facts = items => h("dl", { class: "facts" }, items.map(([k, v, note]) => h("div", {}, h("dt", {}, k), h("dd", {}, v, note && h("small", {}, note)))));
const sourceName = n => named(`source.${n}.label`, n);
const groupName = g => named("group." + g, g);

/* ---------- Accueil ---------- */
function statusOf(st) {
  if (st.phase === "overdue") return ["bad", t("status.overdue"), st.missing_fixings > 1 ? t("status.overdue_many", { n: st.missing_fixings }) : t("status.overdue_text")];
  if (st.stage === "preliminary") {
    const rrp = st.steps.find(x => x.key === "rrp"), srf = st.steps.find(x => x.key === "srf");
    return ["warn", t("status.prelim"), rrp.received ? t("status.prelim_srf", { time: both(srf.at) }) : rrp.due ? t("status.prelim_late") : t("status.prelim_wait", { time: both(rrp.at) })];
  }
  return ["ok", t("status.final"), t(st.phase === "awaiting" ? "status.final_awaiting" : "status.final_day")];
}

function problemText(p) {
  if (p.code === "missing_sources") return t("problem.missing_sources", { sources: p.sources.map(sourceName).join(", ") });
  return p.code === "bad_data" ? t("problem.bad_data", { error: p.error }) : t("problem.unknown");
}

const degradedText = list => [t("degraded.lead"), ...list.map(x => x.key === "issuance" ? x.since ? t("degraded.issuance", { since: day(x.since) }) : t("degraded.issuance_none")
  : x.key === "issuance_gap" ? t("degraded.issuance_gap", { since: day(x.since), until: day(x.until) }) : t("degraded.source", { source: sourceName(x.key), since: day(x.since) })), t("degraded.tail")].join(" ");

function cycleStrip(st, f) {
  const names = { previous: t("cycle.fixing", { day: dayMid(f.prev_date) }), rrp: t("cycle.rrp"), srf: t("cycle.srf"), fixing: t("cycle.fixing", { day: dayMid(f.target_date) }) };
  return h("ol", { class: "cycle", "aria-label": t("cycle.label") }, st.steps.map(x => {
    const miss = !x.received && x.due, last = x.key === "fixing";
    return h("li", { class: x.received ? "done" : miss ? "late" : null }, h("strong", {}, names[x.key]),
      h("span", {}, x.key === "previous" ? t("cycle.published", { rate: rate(f.prev) }) : x.received ? x.key === "rrp" && f.rrp_bn != null ? t("cycle.received_amount", { amount: bn(f.rrp_bn) }) : t("cycle.received")
        : miss ? t("cycle.late") : last ? t("cycle.due_at", { time: stampNY(x.at) }) : t("cycle.due_around", { time: hourNY(x.at) })),
      !x.received && !miss && !sameClock(x.at) && h("span", {}, t("time.here", { time: last ? stamp(x.at) : hourHere(x.at) })));
  }));
}

export function home(root, S) {
  const f = S.forecast;
  if (!f || !S.headline) {
    const waiting = S.refreshing || !S.problem;
    root.replaceChildren(h("h1", {}, t("home.next")), h("div", { style: "margin-top:24px" }, empty(t(waiting ? "home.preparing" : "home.none"),
      S.problem ? `${problemText(S.problem)} ${t("home.retry")}` : t("home.preparing_text"))), sourcesSection(S));
    return Promise.resolve();
  }
  const st = S.status, m = S.headline, stale = st.phase === "overdue", [kind, title, text] = statusOf(st), ok = f.methods.filter(x => x.pred != null), holes = f.degraded?.length > 0;
  const readout = h("div", { class: "readout" },
    h("p", { class: "big", "aria-label": rate(m.pred) }, num(m.pred, 2), h("span", {}, "%")),
    h("p", { class: "move" }, senseIcon(senseAt(m.direction)), t("dir." + senseAt(m.direction)), h("span", { class: "small" }, t("home.on_last", { change: sbp(m.change_bp) }))),
    m.lo != null && h("p", {}, t("home.between", { lo: rate(m.lo), hi: rate(m.hi) }), " ", h("span", { class: "small" }, t("home.interval_note"))),
    h("p", { class: "small" }, rich("home.method", { method: link(m), why: t("home.why_" + m.reason) }), fcst(m.pred) !== rate(m.pred) && " " + t("home.unrounded", { rate: fcst(m.pred) })),
    f.direction && senseBlock(f.direction, m));
  const g = h("div", { style: "min-height:260px" }), hist = h("div", {});
  root.replaceChildren(...[
    S.problem && alertBox(problemText(S.problem), true),
    !S.sources.find(x => x.name === "nyfed_rates")?.last_ok_at && alertBox(t("home.seed")),
    f.policy_stale && alertBox(t("home.policy_stale")),
    f.policy_from_repo && Math.abs(f.d_iorb_bp) > 0 && alertBox(t("home.policy_from_repo", { change: sbp(f.d_iorb_bp, 0) })),
    holes && alertBox(degradedText(f.degraded), true),
    f.rates_partial.length > 0 && !stale && alertBox(t("home.rates_partial", { day: dayMid(f.prev_date), series: f.rates_partial.join(", ") })),
    h("div", { class: "hero-head" }, h("div", {}, h("h1", {}, t("home.title", { day: dayLong(f.target_date) })),
      h("p", { style: "margin-top:6px" }, stale ? t("home.publication_was", { time: stampNY(st.publication_at) }) : t("home.publication", { day: dayMid(st.publication_at), time: both(st.publication_at) }))),
    h("div", {}, state(holes && kind === "ok" ? "warn" : kind, holes && kind !== "bad" ? t("status.incomplete", { title }) : title),
      h("p", { class: "small", style: "max-width:46ch;margin-top:3px" }, text, f.computing && " " + t("status.computing")))),
    g, cycleStrip(st, f),
    h("section", {}, head(t("home.side_title"), t("home.side_text")), side(f, m)),
    whySection(f, m), hist, journalTeaser(S), sourcesSection(S)].filter(Boolean));
  return Promise.all([
    loader(g, api("history?days=60"), d => gauge({ ...d, dates: d.date, forecast: f, head: m, others: ok.filter(x => x.name !== m.name && !x.incomplete), readout, stale, law: !stale && f.direction?.distribution ? f.direction : null })),
    historySection(hist, f, m)]);
}

const best = p => SENSES.reduce((a, b) => p[b] > p[a] ? b : a);
/* Probabilités par rapport au dernier fixing publié. Le signal n'apparaît que si le bilan a fixé une règle et qu'elle est remplie. */
function senseBlock(d, m) {
  const top = best(d.proba), g = d.signal, mid = senseAt(m.direction), p = { p: g && share(g.p), threshold: g && share(g.threshold) };
  return h("div", { class: "sense" }, h("h2", {}, t("signal.title")),
    ["up", "stable", "down"].map(k => h("div", { class: "sense-row" + (k === top ? " likely" : "") }, h("span", {}, senseIcon(k), t("sense." + k)), h("div", { class: "track", "aria-hidden": "true" }, h("i", { style: `width:${d.proba[k] * 100}%` })), h("span", { class: "r num" }, share(d.proba[k])))),
    d.policy_move && h("p", { class: "small" }, t("signal.policy_move")),
    !d.policy_move && top !== mid && h("p", { class: "small" }, t("signal.mismatch", { mid: t("sense_low." + mid), top: t("sense_low." + top) })),
    g && h("div", { class: "signal" }, h("strong", {}, t("signal.strong", { sense: t("sense_low." + g.sense) })),
      h("p", { class: "small" }, g.method !== d.name ? t("signal.other", { method: labelOf({ name: g.method, label: g.label }), ...p }) : t("signal.own", p), " ", pastText(g))),
    d.name !== m.name && h("p", { class: "small" }, rich("signal.from", { method: link(d) })));
}
function pastText(g) {
  if (g.hits_test != null && g.n_test) return t(g.coverage_test != null ? "signal.past_share" : "signal.past", { n: g.n_test, hits: g.hits_test, rate: share(g.hits_test / g.n_test), share: g.coverage_test != null && share(g.coverage_test) });
  return g.hit_rate_test != null ? t("signal.past_rate", { rate: share(g.hit_rate_test) }) : t("signal.past_none");
}

/* Pourquoi cette prévision : chaque bloc dit de quelle méthode il vient. */
function whySection(f, m) {
  const blocks = f.explanations || [];
  if (!blocks.length) return null;
  const from = b => h("p", { class: "small", style: "margin:4px 0 14px" }, rich(b.name === m.name ? "why.from_main" : b.change_bp === m.change_bp ? "why.from_same" : "why.from_other", { method: link(b), change: sbp(b.change_bp), main: sbp(m.change_bp) }));
  const tags = list => list.length ? list.map(x => named("tag." + x, x)).join(", ") : t("why.ordinary");
  const count = (days, k) => days.filter(d => Math.sign(Math.round(d.surprise_bp)) === k).length;
  return h("section", {}, head(t("why.title")), h("div", { class: blocks.length > 1 ? "two even" : null }, blocks.map(b => b.kind === "parts"
    ? h("div", {}, h("h3", {}, t("why.parts")), from(b),
      contributions([...b.parts.map(p => ({ name: named("part." + p.name, p.name), note: named(`part.${p.name}_text`, ""), bp: p.bp })),
        { name: t("why.total"), note: Math.abs(b.raw_bp - b.change_bp) > .05 ? t("why.rounded", { change: sbp(b.change_bp, 0) }) : "", bp: b.raw_bp, total: true }], t("why.parts_label")),
      b.context.length > 0 && h("p", { class: "small", style: "margin-top:14px" }, b.context.map(c => t("why.context", { name: named("part." + c.name, c.name), value: PART_UNITS[c.name] ? bp(c.value) : num(c.value, 1) })).join(" ")))
    : h("div", {}, h("h3", {}, t("why.days")), from(b),
      table([[t("why.col_day")], [t("why.col_context")], [t("why.col_change"), 1]], b.days.map(d => [day(d.date), h("span", { class: "small" }, cap(tags(d.tags))), sbp(d.surprise_bp, 0)]), "days"),
      h("p", { class: "small", style: "margin-top:12px" }, t("why.counts", { n: b.days.length, up: count(b.days, 1), stable: count(b.days, 0), down: count(b.days, -1) }), " ", t("why.today", { tags: tags(b.today_tags) }))))));
}

function side(f, m) {
  const ok = f.methods.filter(x => x.pred != null), vals = [f.prev, ...ok.flatMap(x => [x.pred, x.lo, x.hi])].filter(v => v != null);
  const p = Math.max(.01, (Math.max(...vals) - Math.min(...vals)) * .04), min = Math.min(...vals) - p, max = Math.max(...vals) + p;
  return h("div", {}, h("div", { class: "strip hd" }, h("span", {}, t("home.col_method")), h("div", { style: "display:flex;justify-content:space-between" }, h("span", { class: "num" }, rate(min)), h("span", { class: "num" }, rate(max))),
    h("span", { class: "r" }, t("home.col_forecast")), h("span", { class: "r" }, t("home.col_change")), h("span", { class: "r iv" }, t("home.col_sense"))),
  f.methods.map(x => h("div", { class: "strip row" + (x.name === m.name ? " main" : "") }, h("div", {}, link(x), x.incomplete && h("span", { class: "small warn", style: "display:block;font-weight:400" }, t("home.incomplete"))),
    x.pred == null ? h("div", { class: "plot small" }, t("home.cannot_run"))
      : interval({ lo: x.lo, hi: x.hi, v: x.pred, ref: f.prev, min, max, main: x.name === m.name, label: `${labelOf(x)}, ${fcst(x.pred)}` }),
    h("span", { class: "r num" }, fcst(x.pred)), h("span", { class: "r num" }, sbp(x.change_bp)), h("span", { class: "r iv" }, x.pred == null ? dash : t("dir." + senseAt(x.direction))))));
}

function historySection(el, f, m) {
  const plot = h("div", { class: "sheet" }), opt = ui.home;
  if (!f.methods.some(x => x.name === opt.method)) opt.method = null;   // null : suit la méthode affichée
  const draw = () => loader(plot, api(`history?${opt.days ? `days=${opt.days}&` : ""}method=${encodeURIComponent(opt.method || m.name)}`), d => {
    const none = d.date.map(() => null), r = d.replay || { pred: none, lo: none, hi: none }, i = d.issued?.pred || none;
    return timeChart({ dates: d.date, height: 360, label: t("chart.history"), series: [
      { name: t("chart.replay"), values: r.pred, color: "var(--fc)", width: 1.5, dash: "5 3" }, { name: t("chart.published"), values: d.sofr, color: "var(--ink)", width: 2 },
      { name: t("chart.issued"), values: i, color: "var(--fc)", kind: "dots" }],
    band: opt.days && opt.days <= 130 && r.lo.some(v => v != null) ? { lo: r.lo, hi: r.hi, name: t("chart.interval") } : null });
  });
  const pick = h("select", { onchange: e => { opt.method = e.target.value; draw(); } }, f.methods.map(x => h("option", { value: x.name, selected: x.name === (opt.method || m.name) }, labelOf(x))));
  el.replaceChildren(h("section", {}, head(t("history.title"), t("history.text"),
    h("div", { class: "controls" }, h("label", {}, t("home.col_method"), pick), segmented(t("history.period"), [[21, t("history.m1")], [63, t("history.m3")], [252, t("history.y1")], [0, t("history.all")]], opt.days, v => { opt.days = v; draw(); }))), plot));
  return draw();
}

const headScore = scores => scores.find(x => x.name === "__headline__" && x.stage === "final") || scores.find(x => x.name === "__headline__");
function journalTeaser(S) {
  const j = S.journal, sc = headScore(j.scores);
  return h("section", {}, head(t("journal.title"), t("journal.teaser"), h("a", { href: "#/suivi" }, t("journal.open"))),
    sc ? facts([[t("journal.checked"), int(sc.n)], [t("journal.mae"), bp(sc.mae, 2)], [t("journal.mae_ref"), bp(sc.mae_reference, 2)], [t("journal.within"), pct(sc.within_1bp)]])
      : h("p", { class: "lead" }, j.targets ? t("journal.registered", { n: j.targets }) : t("journal.none")));
}

const LEVEL = { ok: "ok", late: "warn", partial: "warn", down: "bad", missing: "bad", unchecked: "wait" };
const levelState = x => state(LEVEL[x.level], t("level." + x.level));
function sourcesSection(S) {
  return h("section", {}, head(t("data.fresh_title"), null, h("a", { href: "#/donnees" }, t("data.open"))),
    table([[t("data.col_source")], [t("data.col_state")], [t("data.col_last"), 1], [t("data.col_answer"), 1]], S.sources.map(x => [sourceName(x.name), levelState(x), day(x.last), x.last_ok_at ? ago(x.last_ok_at, S.now) : dash]), "stack"),
    S.sources.some(x => x.level === "down") && h("p", { class: "small", style: "margin-top:10px" }, t("data.down_note")));
}

/* ---------- Méthodes ---------- */
export function methods(root) {
  return loader(root, api("methods"), d => {
    const all = d.methods, sel = d.selection, opt = ui.methods, body = h("div", {});
    const fams = [...new Set(all.map(m => m.family))].sort((a, b) => familyOf(a).localeCompare(familyOf(b), lang));
    const g = all.flatMap(m => [gain(m.metrics.valid), gain(m.metrics.test)]).filter(v => v != null);
    const max = Math.max(5, ...g) * 1.08, min = Math.max(Math.min(-5, ...g) * 1.08, -.6 * max), verdicts = all.some(m => m.verdict);   // une méthode très mauvaise ne doit pas écraser les autres
    const draw = () => {
      const val = m => opt.sort === "rank" ? 0 : m.metrics[opt.sort]?.mae ?? 1e6;
      const list = all.filter(m => (!opt.fam || m.family === opt.fam) && (!opt.only || m.retained)).sort((a, b) => val(a) - val(b));
      body.replaceChildren(h("div", { class: "scroll" }, h("table", { class: "rank" }, h("thead", {}, h("tr", {}, h("th", {}, t("home.col_method")), h("th", {}, t("methods.col_gain")),
        ["valid", "test", "fresh"].map(w => h("th", { class: "r" }, win(w))), verdicts && h("th", {}, t("methods.col_verdict")))),
      h("tbody", {}, list.map(m => {
        const a = gain(m.metrics.valid), b = gain(m.metrics.test), main = m.champion || (!sel && !m.reference), v = textOf(m.verdict, m.verdict_en);
        return h("tr", { class: m.reference && "is-ref" }, h("td", { class: "nm" }, link(m), m.champion ? h("span", { class: "mark" }, t("methods.champion")) : m.retained && h("span", { class: "mark" }, t("methods.retained")), h("span", { class: "fam" }, cap(familyOf(m.family)))),
          h("td", { class: "dots" }, a == null && b == null ? h("span", { class: "small" }, t("methods.not_yet")) : gainDots({ valid: a, test: b, min, max, main: main || m.retained, label: t("methods.gain_label", { valid: pct(a, 1), test: pct(b, 1) }) })),
          ["valid", "test", "fresh"].map(w => h("td", { class: "r", "data-l": win(w) }, bp(m.metrics[w]?.mae, 2))), verdicts && h("td", { class: "vd" }, typeof v === "string" ? cap(v) : v || ""));
      })))), list.length ? "" : h("p", { class: "lead" }, t("methods.filter_empty")));
    };
    draw();
    const circle = fill => s("svg", { viewBox: "0 0 14 14", width: 14, height: 14, "aria-hidden": "true" }, s("circle", { cx: 7, cy: 7, r: 5, fill: fill ? "var(--fc)" : "none", stroke: "var(--fc)", "stroke-width": 2 }));
    const option = (value, text, now) => h("option", { value, selected: value === now }, text);
    return [h("h1", {}, t("methods.title")),
      h("p", { class: "lead" }, textOf(sel?.summary_fr, sel?.summary_en) || t("methods.no_review", { n: all.filter(m => m.metrics.valid).length })),
      h("section", { style: "margin-top:36px" }, head(t("methods.ranking"), null, h("div", { class: "controls" },
        h("label", {}, t("methods.family"), h("select", { onchange: e => { opt.fam = e.target.value; draw(); } }, option("", t("methods.all_families"), opt.fam), fams.map(x => option(x, cap(familyOf(x)), opt.fam)))),
        h("label", {}, t("methods.sort"), h("select", { onchange: e => { opt.sort = e.target.value; draw(); } }, option("rank", t(sel ? "methods.sort_review" : "methods.sort_rank"), opt.sort), ["valid", "test", "fresh"].map(w => option(w, t("methods.sort_" + w), opt.sort)))),
        sel && segmented(t("methods.shown"), [[false, t("methods.all")], [true, t("methods.kept")]], opt.only, v => { opt.only = v; draw(); }))),
      h("p", { class: "small", style: "margin-bottom:14px" }, h("span", { class: "dlegend" }, circle(false), win("valid")), h("span", { class: "dlegend" }, circle(true), win("test")), t("methods.legend")),
      body),
      h("section", {}, head(t("methods.how")), h("dl", { class: "facts" }, Object.entries(d.windows).map(([k, w]) => h("div", { style: "max-width:34ch" }, h("dt", {}, spanText(w)), h("dd", { style: "font-size:1.125rem" }, win(k), h("small", {}, named(`win.${k}_note`, "")))))))];
  });
}

const M2 = v => bp(v, 2), S2 = v => sbp(v, 2), M1 = v => bp(v, 1), P0 = v => pct(v);
const METRICS = { mae: M2, mae_anchor: M2, gain_vs_anchor: S2, p_vs_anchor: pval, medae: M2, p90: M1, rmse: M2, bias: S2, within_1bp: P0, dir_bal_acc: P0, cover80: P0, width80: M1, n: int };
const metricTable = M => { const w = Object.keys(M); return table([[t("metric.name")], ...w.map(k => [win(k), 1])], Object.entries(METRICS).filter(([k]) => w.some(x => M[x][k] != null)).map(([k, f]) => [t("metric." + k), ...w.map(x => f(M[x][k]))])); };
const pNote = () => h("p", { class: "small", style: "margin-top:10px;max-width:70ch" }, t("metric.p_note"));
const gainChart = (r, windows) => timeChart({ dates: r.date, zero: true, height: 300, label: t("methods.cum_label"), fmt: v => sbp(v, 0), bands: windowBands(windows, r.date), series: [{ name: t("methods.cum"), values: r.gain_cum_bp, color: "var(--fc)" }] });

export function method(root, name) {
  return loader(root, api("methods/" + encodeURIComponent(name)), d => {
    const r = d.replay, M = d.metrics, L = d.live, last = r && r.date.map((_, i) => i).slice(-15).reverse(), cut = r && Math.max(0, r.date.length - 126), done = Object.keys(M).length > 0;
    const T = M.test, clear = T?.p_vs_anchor != null && T.p_vs_anchor < .05, verdict = textOf(d.verdict, d.verdict_en), notes = fieldOf(d, "notes");
    return [h("a", { class: "back", href: "#/methodes" }, t("methods.back")), h("h1", {}, labelOf(d)), h("p", { class: "lead" }, fieldOf(d, "description") || t("methods.no_description")),
      facts([[t("methods.family"), cap(familyOf(d.family))], d.champion || d.retained ? [t("methods.review"), t(d.champion ? "methods.champion" : "methods.retained")] : verdict && [t("methods.review"), typeof verdict === "string" ? cap(verdict) : verdict],
        [t("methods.next"), L?.pred != null ? fcst(L.pred) : dash, L?.pred != null ? t(L.incomplete ? "methods.on_last_incomplete" : "home.on_last", { change: sbp(L.change_bp) }) : t(L ? "methods.cannot" : "methods.not_live")],
        L?.proba && !L.incomplete && [t("methods.likely"), t("sense." + best(L.proba)), t("methods.split", { up: share(L.proba.up), stable: share(L.proba.stable), down: share(L.proba.down) })],
        T && !d.reference && [t("methods.gain_test"), sbp(T.gain_vs_anchor, 2), t(T.gain_vs_anchor > 0 ? clear ? "methods.better_clear" : "methods.better" : clear ? "methods.worse" : "methods.no_edge")]].filter(Boolean)),
      !done && h("section", {}, empty(t("methods.not_yet"), t("methods.not_yet_text"))),
      r && h("section", {}, head(t("methods.lead_title"), t("methods.lead_text")), h("div", { class: "sheet" }, gainChart(r, d.windows))),
      h("div", { class: "two" }, done && h("section", {}, head(t("methods.measures")), metricTable(M), pNote()),
        r && h("section", {}, head(t("methods.last")), table([[t("journal.col_fixing")], [t("journal.col_published"), 1], [t("methods.col_forecast"), 1], [t("journal.col_error"), 1]], last.map(i => [day(r.date[i]), rate(r.actual[i]), fcst(r.pred[i]), sbp(r.error_bp[i])])))),
      r && h("section", {}, head(t("methods.both"), t("methods.both_text")), h("div", { class: "sheet" }, timeChart({ dates: r.date.slice(cut), height: 320, label: t("methods.both_label", { method: labelOf(d) }),
        series: [{ name: t("chart.published"), values: r.actual.slice(cut), color: "var(--ink)" }, { name: t("chart.replay"), values: r.pred.slice(cut), color: "var(--fc)", width: 1.5, dash: "5 3" }],
        band: r.lo.slice(cut).some(v => v != null) ? { lo: r.lo.slice(cut), hi: r.hi.slice(cut), name: t("chart.interval") } : null }))),
      (notes || d.notebook) && h("section", {}, head(t("methods.notes")), notes && h("p", { class: "lead", style: "margin-top:0" }, notes),
        d.notebook && h("p", { style: "margin-top:12px" }, rich("methods.notebook", { file: h("a", { href: "api/notebooks/" + encodeURIComponent(d.notebook), download: true }, d.notebook) }), lang !== "fr" && ` (${t("app.source_language")})`))];
  });
}

/* ---------- Suivi réel ---------- */
export function journal(root) {
  const opt = ui.journal;
  const load = () => loader(root, api("journal" + (opt.method ? "?method=" + encodeURIComponent(opt.method) : "")), d => {
    const top = [h("h1", {}, t("journal.title")), h("p", { class: "lead" }, t("journal.lead"))];
    if (!d.issued) return [...top, h("div", { style: "margin-top:32px" }, empty(t("journal.empty"), t("journal.empty_text")))];
    const sc = headScore(d.scores), byDay = new Map();
    for (const r of d.rows) byDay.set(r.target_date, { ...byDay.get(r.target_date), [r.stage]: r });
    for (const x of d.missed) if (!byDay.has(x)) byDay.set(x, null);
    const days = [...byDay].sort((x, y) => x[0] < y[0] ? 1 : -1), bars = days.filter(([, x]) => x?.final?.actual != null).slice(0, 90).reverse();
    const pairs = (list, map = new Map()) => { for (const x of list) if (x.name !== "__headline__") map.set(x.name, { ...map.get(x.name), [x.stage]: x }); return [...map.values()]; };
    const relative = x => x.final ? x.final.mae / x.final.mae_reference : 9, others = pairs(d.scores).sort((x, y) => relative(x) - relative(y));
    const senses = pairs(d.senses).map(x => x.final || x.preliminary).sort((x, y) => x.brier - y.brier);
    const sensed = days.some(([, x]) => (x?.final || x?.preliminary)?.p_down != null);
    const said = r => r?.p_down == null ? dash : [`${t("sense." + senseAt(r.sense))} ${share(Math.max(r.p_down, r.p_stable, r.p_up))}`,
      (r.signal || r.d_iorb_bp || r.actual_sense != null) && line([r.signal && t("journal.strong"), r.d_iorb_bp ? t("journal.fed_day") : r.actual_sense != null && t(r.sense === r.actual_sense ? "journal.right" : "journal.wrong")].filter(Boolean).join(", "))];
    const cell = r => r ? [fcst(r.pred), line(stamp(r.issued_at)), r.degraded && line(t("journal.incomplete"))] : dash;
    const mute = key => h("span", { class: "mute" }, t(key));
    return [...top,
      sc ? facts([[t("journal.shown_checked"), int(sc.n), t(sc.stage === "final" ? "journal.since_final" : "journal.since_prelim", { time: stamp(d.started_at) })], [t("journal.mae"), bp(sc.mae, 2)], [t("journal.mae_ref"), bp(sc.mae_reference, 2)], [t("journal.within"), pct(sc.within_1bp)], [t("journal.cover"), pct(sc.cover80)]])
        : facts([[t("journal.pending"), int(d.targets), t("journal.pending_note")]]),
      sc && sc.n < 30 && h("p", { class: "small", style: "margin-top:14px;max-width:70ch" }, t("journal.few", { n: sc.n })),
      h("section", {}, head(t(opt.method ? "journal.of_method" : "journal.of_home"), t("journal.error_def"), h("div", { class: "controls" },
        h("label", {}, t("journal.show"), h("select", { onchange: e => { opt.method = e.target.value; load(); } }, h("option", { value: "" }, t("journal.home_option")), d.methods.map(m => h("option", { value: m.name, selected: m.name === opt.method }, labelOf(m))))),
        h("a", { href: "api/journal.csv", download: true }, t("journal.download")))),
      bars.length > 1 && h("div", { class: "sheet", style: "margin-bottom:20px" }, h("p", { class: "small" }, t("journal.bars")), errorBars({ dates: bars.map(x => x[0]), values: bars.map(x => x[1].final.error_bp), label: t("journal.bars_label") })),
      table([[t("journal.col_fixing")], [t("journal.col_prelim"), 1], [t("journal.col_final"), 1], [t("chart.interval"), 1], [t("journal.col_published"), 1], [t("journal.col_error"), 1], ...(sensed ? [[t("journal.col_sense"), 1]] : [])], days.slice(0, 80).map(([date, x]) => {
        if (!x) return [day(date), mute("journal.not_issued"), mute("journal.not_issued"), dash, dash, dash, ...(sensed ? [dash] : [])];
        const r = x.final || x.preliminary;
        return [day(date), cell(x.preliminary), cell(x.final), r.lo == null ? dash : t("chart.range", { lo: lang === "fr" ? num(r.lo, 2) : rate(r.lo), hi: rate(r.hi) }),
          r.actual == null ? mute("journal.awaiting") : [rate(r.actual), r.revised != null && line(t("journal.revised", { rate: rate(r.revised) }))],
          x.final || r.actual == null ? sbp(r.error_bp) : [sbp(r.error_bp), line(t("journal.prelim_low"))], ...(sensed ? [said(r)] : [])];
      }), "stack three"),
      h("p", { class: "small", style: "margin-top:14px;max-width:80ch" }, t("journal.note"))),
      others.length > 0 && h("section", {}, head(t("journal.all_title"), t("journal.all_text")),
        table([[t("home.col_method")], [t("journal.col_checked"), 1], [t("journal.mae"), 1], [t("journal.col_ref"), 1], [t("journal.within"), 1], [t("journal.col_prelim_mae"), 1]], others.map(x => { const y = x.final || {};
          return [link(x.final || x.preliminary), int(y.n ?? 0), bp(y.mae, 2), bp(y.mae_reference, 2), pct(y.within_1bp), bp(x.preliminary?.mae, 2)]; }), "stack")),
      senses.length > 0 && h("section", {}, head(t("journal.sense_title"), t("journal.sense_text")),
        table([[t("home.col_method")], [t("journal.col_checked"), 1], [t("journal.col_right"), 1], [t("journal.col_stated"), 1], [t("journal.col_stable"), 1], [t("journal.col_brier"), 1], [t("journal.col_signals"), 1]], senses.map(x => [[link(x), x.stage !== "final" && h("span", { class: "small" }, " " + t("journal.prelim_tag"))], int(x.n), pct(x.hit_rate), pct(x.announced), pct(x.stable_share), num(x.brier, 2),
          !x.has_rule ? dash : x.signals ? t("journal.hits", { n: x.signals, hits: x.signal_hits }) : t("journal.no_signal")]), "stack"),
        h("p", { class: "small", style: "margin-top:12px;max-width:76ch" }, t("journal.sense_note")))];
  });
  return load();
}

/* ---------- Données ---------- */
const FORMAT = { bp: M1, bn, pct: v => pct(v, 2), ratio: v => num(v, 2), sd: v => `${num(v)}\u00a0${t("unit.sd")}`, points: v => `${num(v)}\u00a0${t("unit.points")}`, none: v => num(v), n: int,
  bool: v => t(v ? "data.yes" : "data.no"), weekday: v => cap(weekday(v)) };
const value = (v, name) => v == null ? dash : FORMAT[unitOf(name)](v);
export function data(root) {
  return loader(root, api("sources"), d => [h("h1", {}, t("data.title")), h("p", { class: "lead" }, t("data.lead")),
    h("section", { style: "margin-top:36px" }, head(t("data.sources"), d.refreshing ? t("data.refreshing") : d.next_refresh_at ? t("data.next", { time: stamp(d.next_refresh_at) }) : null),
      table([[t("data.col_source")], [t("data.col_content")], [t("data.col_state")], [t("data.col_last"), 1], [t("data.col_answer"), 1], [t("data.col_rows"), 1]], d.sources.map(x => [
        [h("strong", { style: "font-weight:600" }, sourceName(x.name)), line(named(`source.${x.name}.provider`, ""))], h("span", { class: "small" }, named(`source.${x.name}.content`, "")),
        [levelState(x), x.level === "down" && line(t("data.last_try", { ago: ago(x.checked_at, d.now) })), x.partial && line(t("data.no_answer", { series: x.partial.map(p => p.toUpperCase()).join(", ") }))],
        [day(x.last), x.level === "late" && line(t("data.days_old", { n: x.business_days_old }))], x.last_ok_at ? ago(x.last_ok_at, d.now) : dash, int(x.rows)]), "stack")),
    h("section", {}, head(t("data.variables"), d.target_date ? t("data.variables_text", { day: dayLong(d.target_date) }) : null),
      d.variables.length ? d.variables.map((g, i) => h("details", { class: "group", open: i === 0 }, h("summary", {}, groupName(g.group), h("span", {}, named(`group.${g.group}_text`, ""))),
        table([[t("data.col_variable")], [t("data.col_value"), 1], [t("data.col_before"), 1], [t("data.col_position"), 1]], g.items.map(x => [named("var." + x.name, x.name), value(x.value, x.name), value(x.previous, x.name),
          x.percentile == null ? dash : h("span", { class: "pct", role: "img", "aria-label": t("data.percentile", { p: pct(x.percentile) }) }, h("i", { style: `left:calc(${x.percentile}% - 1.5px)` }))]), "vars")))
        : empty(t("data.no_variables"), t("data.no_variables_text")))]);
}

/* ---------- Atelier ---------- */
const labName = k => named("lab.model." + k, k);
const years = n => n ? t("lab.years", { years: n }) : t("lab.all_years");
export function workshop(root) {
  const lab = ui.lab;
  return loader(root, api("workshop"), w => {
    const cfg0 = lab.cfg || { groups: ["sofr", "calendar"], model: w.models[0], regularisation: "moyenne", years: 0 };
    const out = h("div", { "aria-live": "polite" }), btn = h("button", { class: "btn", type: "submit" }), msg = h("p", { class: "small", role: "alert", style: "margin-top:10px" });
    const show = () => {   // reflète l'état de l'essai, qui survit à un changement de langue
      const busy = !!lab.promise;
      btn.disabled = busy || !w.ready; btn.textContent = t(busy ? "lab.running" : "lab.run"); out.style.opacity = busy ? .5 : "";
      msg.textContent = !w.ready ? t("error.not_ready") : lab.error ? errorText(lab.error) : "";
      out.replaceChildren(...(lab.result ? result(lab.result) : [empty(t("lab.idle"), t("lab.idle_text"))]));
    };
    const read = () => { const f = new FormData(form); return { groups: f.getAll("groups"), model: f.get("model"), regularisation: f.get("regularisation"), years: +f.get("years") }; };
    const follow = () => { lab.promise?.finally(() => out.isConnected && show()); show(); };
    const opt = (type, name, val, checked, title, note) => h("label", { class: "opt" }, h("input", { type, name, value: val, checked }), h("span", {}, title), note && h("small", {}, note));
    const form = h("form", { onchange: () => { lab.cfg = read(); }, onsubmit: e => {
      e.preventDefault();
      lab.cfg = read(); lab.error = null;
      if (!lab.cfg.groups.length) { lab.error = new ApiError("lab.pick_one"); show(); return; }
      lab.promise = api("train", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(lab.cfg) })
        .then(r => { lab.result = r; }, err => { lab.error = err; }).then(() => { lab.promise = null; });
      follow();
    } },
    h("fieldset", {}, h("legend", {}, t("lab.variables")), Object.keys(w.groups).map(g => opt("checkbox", "groups", g, cfg0.groups.includes(g), groupName(g), named(`group.${g}_text`, "")))),
    h("fieldset", {}, h("legend", {}, t("lab.model")), w.models.map(k => opt("radio", "model", k, k === cfg0.model, labName(k), named(`lab.model.${k}_text`, "")))),
    h("fieldset", {}, h("legend", {}, h("label", { for: "reg" }, t("lab.prudence"))), h("select", { id: "reg", name: "regularisation" }, w.regularisation.map(x => h("option", { value: x, selected: x === cfg0.regularisation }, named("lab.reg." + x, x)))), h("p", { class: "small", style: "margin-top:6px" }, t("lab.prudence_text"))),
    h("fieldset", {}, h("legend", {}, h("label", { for: "yrs" }, t("lab.training"))), h("select", { id: "yrs", name: "years" }, w.years.map(x => h("option", { value: x, selected: x === cfg0.years }, years(x))))), btn, msg);
    follow();
    return [h("h1", {}, t("lab.title")), h("p", { class: "lead" }, t("lab.lead")), h("div", { class: "lab" }, form, out)];
  });
}
function result(d) {
  const cfg = d.config, V = d.windows.valid, T = d.windows.test, f = d.forecast, dates = d.replay.date, spans = { valid: [dates[0], dates[V.n - 1]], test: [dates[V.n], dates.at(-1)] };
  const inV = V.gain_vs_anchor > 0, inT = T.gain_vs_anchor > 0, sure = T.p_vs_anchor < .05 && V.p_vs_anchor < .05;
  return [h("h2", {}, t(inV && inT ? sure ? "lab.win_both" : "lab.win_slight" : inT ? "lab.win_test" : inV ? "lab.win_valid" : "lab.win_none")),
    h("p", { class: "small", style: "margin-top:6px" }, t("lab.recap", { model: labName(cfg.model), prudence_label: t("lab.prudence"), prudence: named("lab.reg." + cfg.regularisation, cfg.regularisation).toLowerCase(), training: years(cfg.years), groups: cfg.groups.map(groupName).join(", ") })),
    facts([[t("lab.mae_valid"), bp(V.mae, 2), t("lab.reference", { value: bp(V.mae_anchor, 2) })], [t("lab.mae_test"), bp(T.mae, 2), t("lab.reference", { value: bp(T.mae_anchor, 2) })],
      f && [t("methods.next"), fcst(f.pred), t("lab.next_note", { lo: rate(f.lo), hi: rate(f.hi), day: day(f.target_date) })]].filter(Boolean)),
    h("div", { class: "sheet", style: "margin-top:28px" }, h("h3", {}, t("methods.cum_label")), gainChart(d.replay, spans)),
    h("div", { style: "margin-top:28px" }, metricTable(d.windows), pNote()),
    h("p", { class: "small", style: "margin-top:12px;max-width:70ch" }, t("lab.luck"))];
}

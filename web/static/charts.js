// Graphiques SVG maison : un seul axe, repère au survol et au clavier, tableau de valeurs en secours.
import { labelOf, t } from "./i18n.js";
import { h, s, rate, fcst, share, sbp, day, dayTiny, month, year, num } from "./lib.js";

const steps = [0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000];
export function ticks(lo, hi, count) {
  const st = steps.find(x => (hi - lo) / x <= count) || (hi - lo) / count, out = [];
  for (let k = Math.ceil(lo / st - 1e-9); k * st <= hi + 1e-9; k++) out.push(+(k * st).toFixed(6));
  return { values: out, step: st };
}
const decimals = st => st >= 1 ? 0 : st >= 0.1 && Math.abs(st * 10 - Math.round(st * 10)) < 1e-9 ? 1 : 2;

// Redessine à chaque changement de largeur.
export function responsive(el, draw) {
  let w = 0;
  const ro = new ResizeObserver(() => {
    if (!el.isConnected && w) return ro.disconnect();
    const n = Math.round(el.clientWidth);
    if (n && n !== w) { w = n; draw(n); }
  });
  ro.observe(el);
  return el;
}

function path(xs, ys, step) {
  let d = "", pen = false;
  for (let i = 0; i < ys.length; i++) {
    if (ys[i] == null || isNaN(ys[i])) { pen = false; continue; }
    d += !pen ? `M${xs[i].toFixed(1)} ${ys[i].toFixed(1)}` : step ? `H${xs[i].toFixed(1)}V${ys[i].toFixed(1)}` : `L${xs[i].toFixed(1)} ${ys[i].toFixed(1)}`;
    pen = true;
  }
  return d;
}

export function showTip(box, tip, x, y, title, rows) {
  tip.replaceChildren(h("b", {}, title), ...rows.map(([color, value, name]) => h("div", {}, color && h("i", { style: `border-color:${color}` }), h("b", {}, value), h("span", {}, name))));
  tip.hidden = false;
  const w = tip.offsetWidth, W = box.clientWidth;
  tip.style.transform = `translate(${Math.max(0, x + 14 + w > W ? x - w - 14 : x + 14)}px, ${Math.max(0, y)}px)`;
}

/* series : [{name, values, color, kind: "line"|"dots", dash, width, step}], band : {lo, hi, name} */
export function timeChart({ dates, series, band, bands = [], fmt = v => rate(v), height = 320, zero = false, label, unit = "", tipExtra }) {
  const live = series.filter(x => x.values.some(v => v != null));
  const box = h("div", { class: "chart" }), tip = h("div", { class: "tip", hidden: true });
  const swatch = x => s("svg", { viewBox: "0 0 22 12", "aria-hidden": "true" }, x.kind === "dots"
    ? s("circle", { cx: 11, cy: 6, r: 4, fill: x.color }) : s("path", { d: "M0 6H22", stroke: x.color, "stroke-width": x.width || 2, "stroke-dasharray": x.dash }));
  const legend = live.length + (band ? 1 : 0) > 1 && h("div", { class: "legend" }, live.map(x => h("span", {}, swatch(x), x.name)),
    band && h("span", {}, s("svg", { viewBox: "0 0 22 12", "aria-hidden": "true" }, s("rect", { width: 22, height: 12, fill: "var(--wash)" })), band.name));
  const n = dates.length;

  responsive(box, W => {
    const H = W < 560 ? Math.min(height, 260) : height, m = { l: 4, r: 52, t: 14, b: 26 };
    const all = [...live.flatMap(x => x.values), ...(band ? [...band.lo, ...band.hi] : []), ...(zero ? [0] : [])].filter(v => v != null);
    let lo = Math.min(...all), hi = Math.max(...all);
    const pad = (hi - lo || 0.05) * 0.06; lo -= pad; hi += pad;
    const X = i => m.l + (n > 1 ? i / (n - 1) : .5) * (W - m.l - m.r), Y = v => m.t + (hi - v) / (hi - lo) * (H - m.t - m.b);
    const xs = dates.map((_, i) => X(i)), scale = ticks(lo, hi, H < 300 ? 4 : 6), dec = zero ? decimals(scale.step) : 2;
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img", tabindex: 0, "aria-label": t("chart.hint", { label }) });
    const bandNames = [];
    for (const b of bands) {
      const a = dates.findIndex(d => d >= b.from), z = dates.findLastIndex(d => d <= b.to);
      if (a < 0 || z < a) continue;
      if (b.shade) svg.append(s("rect", { x: xs[a], y: m.t, width: Math.max(1, xs[z] - xs[a]), height: H - m.t - m.b, fill: "var(--shade)" }));
      if (xs[z] - xs[a] > b.name.length * 6.5) bandNames.push(s("text", { x: xs[a] + 6, y: m.t + 13, class: "halo on-sheet" }, b.name));
    }
    for (const v of scale.values) svg.append(s("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), stroke: v === 0 && zero ? "var(--rule2)" : "var(--grid)" }),
      s("text", { x: W - m.r + 8, y: Y(v) + 4 }, num(v, dec) + unit));
    svg.append(...bandNames);
    // Repères de date : début d'année, de trimestre, de mois ou simple cadence selon la durée affichée.
    const span = (new Date(dates[n - 1]) - new Date(dates[0])) / 864e5, max = Math.max(2, Math.floor((W - m.r) / 92));
    const key = span > 1100 ? year : span > 100 ? month : null;
    let marks = key ? dates.map((d, i) => i && key(d) !== key(dates[i - 1]) ? i : -1).filter(i => i > 0) : dates.map((_, i) => i);
    marks = marks.filter((_, k) => k % Math.ceil(marks.length / max) === 0);
    for (const i of marks) if (xs[i] < W - m.r - 20 && xs[i] > 14 || !key && i === 0)
      svg.append(s("line", { x1: xs[i], x2: xs[i], y1: H - m.b, y2: H - m.b + 5, stroke: "var(--rule2)" }), s("text", { x: xs[i], y: H - 6, "text-anchor": i === 0 ? "start" : "middle" }, (key || dayTiny)(dates[i])));
    if (band) {
      let run = [];
      const flush = () => { if (run.length > 1) svg.append(s("path", { d: "M" + run.map(i => `${xs[i].toFixed(1)} ${Y(band.hi[i]).toFixed(1)}`).join("L") + "L" + run.reverse().map(i => `${xs[i].toFixed(1)} ${Y(band.lo[i]).toFixed(1)}`).join("L") + "Z", fill: "var(--wash)" })); run = []; };
      for (let i = 0; i < n; i++) band.lo[i] != null && band.hi[i] != null ? run.push(i) : flush();
      flush();
    }
    for (const x of live) {
      const ys = x.values.map(v => v == null ? null : Y(v));
      if (x.kind === "dots") ys.forEach((y, i) => y != null && svg.append(s("circle", { cx: xs[i], cy: y, r: 4, fill: x.color, stroke: "var(--sheet)", "stroke-width": 1.5 })));
      else svg.append(s("path", { d: path(xs, ys, x.step), fill: "none", stroke: x.color, "stroke-width": x.width || 2, "stroke-dasharray": x.dash, "stroke-linejoin": "round", "stroke-linecap": x.dash ? "butt" : "round" }));
    }
    const hair = s("line", { y1: m.t, y2: H - m.b, stroke: "var(--ink2)", visibility: "hidden" }), dots = live.map(x => s("circle", { r: 4.5, fill: x.color, stroke: "var(--sheet)", "stroke-width": 2, visibility: "hidden" }));
    svg.append(hair, ...dots);
    let at = n - 1;
    const show = i => {
      at = Math.max(0, Math.min(n - 1, i));
      hair.setAttribute("x1", xs[at]); hair.setAttribute("x2", xs[at]); hair.setAttribute("visibility", "visible");
      live.forEach((x, k) => { const v = x.values[at]; dots[k].setAttribute("visibility", v == null ? "hidden" : "visible"); if (v != null) { dots[k].setAttribute("cx", xs[at]); dots[k].setAttribute("cy", Y(v)); } });
      showTip(box, tip, xs[at], m.t, day(dates[at]), [...live.filter(x => x.values[at] != null).map(x => [x.color, fmt(x.values[at]), x.name]),
        ...(band && band.lo[at] != null ? [["var(--wash)", t("chart.range", { lo: fmt(band.lo[at]), hi: fmt(band.hi[at]) }), band.name]] : []), ...(tipExtra ? tipExtra(at) : [])]);
    };
    const hide = () => { tip.hidden = true; [hair, ...dots].forEach(e => e.setAttribute("visibility", "hidden")); };
    svg.addEventListener("pointermove", e => show(Math.round((e.clientX - svg.getBoundingClientRect().left - m.l) / (W - m.l - m.r) * (n - 1))));
    svg.addEventListener("pointerleave", hide);
    svg.addEventListener("blur", hide);
    svg.addEventListener("focus", () => svg.matches(":focus-visible") && show(at));
    svg.addEventListener("keydown", e => {
      const k = { ArrowLeft: at - 1, ArrowRight: at + 1, PageUp: at - 20, PageDown: at + 20, Home: 0, End: n - 1 }[e.key];
      if (k != null) { e.preventDefault(); show(k); } else if (e.key === "Escape") hide();
    });
    box.replaceChildren(svg, tip);
  });

  const values = h("details", { class: "values" }, h("summary", {}, t("chart.values")));
  values.addEventListener("toggle", () => {   // construit à la demande : jusqu'à 2 000 lignes
    if (!values.open || values.children.length > 1) return;
    const cols = [...live, ...(band ? [{ name: t("chart.low"), values: band.lo }, { name: t("chart.high"), values: band.hi }] : [])];
    const row = (d, i) => h("tr", {}, h("td", {}, day(d)), cols.map(c => h("td", { class: "r" }, c.values[i] == null ? "–" : fmt(c.values[i]))));
    values.append(h("div", { class: "scroll", tabindex: 0 }, h("table", {},
      h("thead", {}, h("tr", {}, h("th", {}, t("chart.date")), cols.map(c => h("th", { class: "r" }, c.name)))), h("tbody", {}, dates.map(row).reverse()))));
  });
  return h("figure", {}, legend, box, values);
}

/* La réglette : les derniers fixings, une règle graduée au point de base, et la place du prochain. */
export function gauge({ dates, sofr, iorb, forecast, head, others, readout, stale, law }) {
  const el = h("div", { class: "gauge" + (stale ? " stale" : "") }, readout);
  responsive(el, W => {
    el.querySelectorAll(":scope > svg, :scope > .tip").forEach(x => x.remove());
    const narrow = matchMedia("(max-width: 720px)").matches, side = narrow ? 0 : W < 960 ? 290 : 360;
    const H = narrow ? 260 : Math.max(440, readout.offsetHeight + 4), m = { t: 14, b: 30 }, slot = law ? narrow ? 118 : 176 : narrow ? 84 : 128, ruler = 62;
    el.style.height = narrow ? "" : H + "px";
    const right = W - side, x2 = right - slot, x1 = x2 - ruler, count = Math.min(sofr.length, narrow ? 16 : Math.floor(x1 / 17));
    const S = sofr.slice(-count), I = iorb.slice(-count), DD = dates.slice(-count), step = x1 / count;
    const near = v => v != null && Math.abs(v - S.at(-1)) <= Math.max(.12, Math.max(...S) - Math.min(...S));
    const cells = law ? law.distribution.change_bp.map((c, i) => ({ c, p: law.distribution.p[i], v: forecast.prev + c / 100 })) : [];
    const vals = [...S, head.pred, head.lo, head.hi, ...(law ? cells.filter(x => x.p >= .01).map(x => x.v) : others.map(o => o.pred)), ...I.filter(near)].filter(v => v != null);
    let lo = Math.min(...vals), hi = Math.max(...vals);
    const pad = Math.max(.015, (hi - lo) * .085); lo -= pad * (narrow ? 2 : 1); hi += pad;
    const Y = v => m.t + (hi - v) / (hi - lo) * (H - m.t - m.b), px = Y(lo) - Y(lo + .01);
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", tabindex: 0, "aria-label": t("chart.hint", { label: t("chart.gauge", { n: count, day: day(forecast.target_date), rate: rate(head.pred) }) }) });
    // Règle graduée : un trait par point de base quand la place le permet.
    svg.append(s("rect", { x: x1, y: m.t, width: ruler, height: H - m.t - m.b, fill: "var(--sheet)" }));
    const minor = px >= 5 ? 1 : px >= 1.4 ? 5 : 10, major = minor === 1 ? (px >= 15 ? 2 : 5) : minor * (px * minor >= 9 ? 2 : 5);
    for (let k = Math.ceil(lo * 100 - 1e-6); k <= hi * 100 + 1e-6; k++) {
      if (k % minor) continue;
      const big = k % major === 0, y = Y(k / 100);
      svg.append(s("line", { x1, x2: x1 + (big ? 10 : 5), y1: y, y2: y, stroke: "var(--rule2)" }), s("line", { x1: x2 - (big ? 10 : 5), x2, y1: y, y2: y, stroke: "var(--rule2)" }));
      if (big) svg.append(s("line", { x1: 0, x2: x1, y1: y, y2: y, stroke: "var(--grid)" }), y > m.t + 5 && y < H - m.b - 3 ? s("text", { x: (x1 + x2) / 2, y: y + 4.5, "text-anchor": "middle" }, num(k / 100, 2)) : "");
    }
    // IORB : repère de politique monétaire, même unité, tracé seulement s'il est proche.
    const iorbNames = [];
    if (I.some(near)) {
      let d = ""; I.forEach((v, i) => { if (near(v)) d += `M${i * step} ${Y(v)}H${(i + 1) * step}`; });
      svg.append(s("path", { d, stroke: "var(--ref)", "stroke-width": 1.5, "stroke-dasharray": "6 4" }));
      const name = (i, x, anchor) => {   // du côté de la ligne où passent le moins de fixings
        const from = Math.max(0, Math.floor((anchor === "end" ? x - 84 : x) / step)), seg = S.slice(from, from + Math.ceil(84 / step)), y = Y(I[i]);
        const below = seg.filter(v => v > I[i]).length >= seg.length / 2 && y + 18 < H - m.b || y < 34;
        return s("text", { x, y: y + (below ? 16 : -7), "text-anchor": anchor, class: "halo" }, `IORB ${rate(I[i])}`);
      };
      const i = I.findIndex(near);
      if (!narrow && near(I.at(-1)) && Math.abs(I.at(-1) - I[i]) > 1e-9) iorbNames.push(name(count - 1, x1 - 6, "end"));
      iorbNames.push(name(i, i * step + 2, "start"));
    }
    // Fixings publiés : une valeur par jour, donc des paliers.
    let link = "";
    S.forEach((v, i) => { if (i) link += `M${i * step} ${Y(S[i - 1])}V${Y(v)}`; });
    svg.append(s("path", { d: link, stroke: "var(--rule2)", "stroke-width": 1 }), s("path", { d: S.map((v, i) => `M${i * step + 1} ${Y(v)}H${(i + 1) * step - 1}`).join(""), stroke: "var(--ink)", "stroke-width": 4 }), ...iorbNames);
    // Le prochain fixing : intervalle, autres méthodes, prévision affichée.
    const c = stale ? "var(--ref)" : "var(--fc)";
    if (law) {
      const top = Math.max(...cells.map(x => x.p)), room = slot - (narrow ? 38 : 46), thick = Math.max(1.5, Math.min(20, px - 2)), named = px >= 13;
      for (const x of cells) {
        const y = Y(x.v), mine = Math.abs(x.v - head.pred) < .005;
        if (y < m.t || y > H - m.b) continue;
        svg.append(s("rect", { x: x2, y: y - thick / 2, width: Math.max(1, x.p / top * room), height: thick, fill: c, opacity: mine ? 1 : .42 }));
        if (named ? x.p >= .04 : x.p === top) svg.append(s("text", { x: x2 + x.p / top * room + 6, y: y + 4.5, class: x.p === top ? "strong" : null }, share(x.p)));
      }
    } else if (head.lo != null) svg.append(s("rect", { x: x2, y: Y(head.hi), width: slot, height: Math.max(2, Y(head.lo) - Y(head.hi)), fill: "var(--wash)" }));
    if (!law) others.forEach(o => svg.append(s("line", { x1: x2 + 10, x2: right - 10, y1: Y(o.pred), y2: Y(o.pred), stroke: "var(--ref)", "stroke-width": 1.5 })));
    if (!law) svg.append(s("rect", { x: x2, y: Y(head.pred) - 4, width: slot, height: 8, fill: c }));
    const every = Math.ceil(76 / step);
    DD.forEach((d, i) => { if ((count - 1 - i) % every === 0 && (i + .5) * step > 24) svg.append(s("text", { x: (i + .5) * step, y: H - 6, "text-anchor": "middle" }, dayTiny(d))); });
    svg.append(s("text", { x: x2 + slot / 2, y: H - 6, "text-anchor": "middle", class: "strong" }, dayTiny(forecast.target_date)));

    const tip = h("div", { class: "tip", hidden: true }), lift = s("rect", { height: 10, fill: "none", stroke: "var(--ink)", "stroke-width": 1, visibility: "hidden" });
    svg.append(lift);
    let at = count;
    const show = i => {
      at = Math.max(0, Math.min(count, i));
      const next = at === count, x = next ? x2 : at * step, v = next ? head.pred : S[at];
      for (const [k, a] of Object.entries({ x: x - 1, y: Y(v) - 6, width: (next ? slot : step) + 2, height: 12, visibility: "visible" })) lift.setAttribute(k, a);
      const off = narrow ? svg.getBoundingClientRect().top - el.getBoundingClientRect().top : 0;
      showTip(el, tip, x + step / 2, off + Math.max(0, Y(v) - 84), day(next ? forecast.target_date : DD[at]), next
        ? law ? [...cells].sort((a, b) => b.p - a.p).slice(0, 6).sort((a, b) => b.v - a.v).map(x => [c, share(x.p), t("chart.outcome", { rate: rate(x.v), change: sbp(x.c, 0) })])
          : [[c, fcst(v), labelOf(head)], ...others.slice(0, 7).map(o => ["var(--ref)", fcst(o.pred), labelOf(o)])]
        : [["var(--ink)", rate(v), t("chart.published")], ["var(--ref)", rate(I[at]), "IORB"]]);
    };
    const hide = () => { tip.hidden = true; lift.setAttribute("visibility", "hidden"); };
    svg.addEventListener("pointermove", e => { const x = e.clientX - svg.getBoundingClientRect().left; x > right ? hide() : show(x > x1 ? count : Math.floor(x / step)); });
    svg.addEventListener("pointerleave", hide); svg.addEventListener("blur", hide);
    svg.addEventListener("focus", () => svg.matches(":focus-visible") && show(at));
    svg.addEventListener("keydown", e => { const k = { ArrowLeft: at - 1, ArrowRight: at + 1, Home: 0, End: count }[e.key]; if (k != null) { e.preventDefault(); show(k); } else if (e.key === "Escape") hide(); });

    if (!narrow) {   // le grand chiffre se place à la hauteur de sa valeur sur la règle
      const big = readout.querySelector(".big"), mid = big.offsetTop + big.offsetHeight / 2, y = Y(head.pred);
      const top = Math.max(0, Math.min(H - readout.offsetHeight, y - mid)), at2 = top + mid;
      readout.style.top = top + "px";
      svg.append(s("path", { d: `M${law ? right + 2 : right} ${y}H${right + 10}L${W - readout.offsetWidth - 14} ${at2}`, fill: "none", stroke: c, "stroke-width": 1.5 }));
    } else readout.style.top = "";
    el.append(svg, tip);
  });
  return el;
}

/* Une ligne de comparaison : intervalle et point sur un axe commun. */
export function interval({ lo, hi, v, ref, min, max, main, label }) {
  const el = h("div", { class: "plot" });
  responsive(el, W => {
    const H = 46, X = x => 6 + (x - min) / (max - min) * (W - 12), c = main ? "var(--fc)" : "var(--ref)";
    el.replaceChildren(s("svg", { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none", role: "img", "aria-label": label },
      s("line", { x1: X(ref), x2: X(ref), y1: 0, y2: H, stroke: "var(--ink)", "stroke-width": 1 }),
      lo != null && s("rect", { x: X(lo), y: H / 2 - 5, width: Math.max(2, X(hi) - X(lo)), height: 10, fill: main ? "var(--wash)" : "var(--grid)" }),
      s("rect", { x: X(v) - 2.5, y: H / 2 - 10, width: 5, height: 20, fill: c })));
  });
  return el;
}

/* Gain face à la référence, deux fenêtres sur un axe commun. */
export function gainDots({ valid, test, min, max, main, label }) {
  const el = h("div", {});
  responsive(el, W => {
    const H = 48, X = x => 8 + (Math.max(min, Math.min(max, x)) - min) / (max - min) * (W - 16), c = main ? "var(--fc)" : "var(--ref)", y = H / 2;
    const clip = v => v != null && v < min, P = v => clip(v) ? X(min) + 8 : X(v);   // hors échelle : chevron
    el.replaceChildren(s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": label }, s("line", { x1: X(0), x2: X(0), y1: 0, y2: H, stroke: "var(--ink)" }),
      valid != null && test != null && s("line", { x1: P(valid), x2: P(test), y1: y, y2: y, stroke: c, "stroke-width": 1.5 }),
      valid != null && s("circle", { cx: P(valid), cy: y, r: 5, fill: "var(--page)", stroke: c, "stroke-width": 2 }),
      test != null && s("circle", { cx: P(test), cy: y, r: 6, fill: c }),
      (clip(valid) || clip(test)) && s("path", { d: `M${X(min) - 1} ${y - 5}l-5 5 5 5`, fill: "none", stroke: c, "stroke-width": 1.5 })));
  });
  return el;
}

/* Erreurs signées par fixing : barres depuis zéro. */
export function errorBars({ dates, values, label, height = 200 }) {
  const box = h("div", { class: "chart" }), tip = h("div", { class: "tip", hidden: true });
  responsive(box, W => {
    const m = { l: 4, r: 46, t: 10, b: 24 }, n = values.length, H = height, hi = Math.max(1, ...values.map(Math.abs)) * 1.08;
    const w = (W - m.l - m.r) / n, Y = v => m.t + (hi - v) / (2 * hi) * (H - m.t - m.b), scale = ticks(-hi, hi, 5);
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img", tabindex: 0, "aria-label": t("chart.hint", { label }) });
    for (const v of scale.values) svg.append(s("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), stroke: v ? "var(--grid)" : "var(--rule2)" }), s("text", { x: W - m.r + 8, y: Y(v) + 4 }, num(v, decimals(scale.step))));
    const bw = Math.max(1, Math.min(18, w - 2)), bars = values.map((v, i) => s("rect", { x: m.l + (i + .5) * w - bw / 2, y: Math.min(Y(0), Y(v)), width: bw, height: Math.max(1.5, Math.abs(Y(v) - Y(0))), fill: "var(--fc)" }));
    const every = Math.ceil(80 / w);
    dates.forEach((d, i) => { if ((n - 1 - i) % every === 0 && (i + .5) * w > 20) svg.append(s("text", { x: m.l + (i + .5) * w, y: H - 5, "text-anchor": "middle" }, dayTiny(d))); });
    svg.append(...bars);
    let at = n - 1;
    const hide = () => { tip.hidden = true; bars[at].removeAttribute("opacity"); };
    const show = i => { bars[at].removeAttribute("opacity"); at = Math.max(0, Math.min(n - 1, i)); bars[at].setAttribute("opacity", .6); showTip(box, tip, m.l + (at + .5) * w, 0, day(dates[at]), [["var(--fc)", sbp(values[at]), t("chart.error")]]); };
    svg.addEventListener("pointermove", e => show(Math.floor((e.clientX - svg.getBoundingClientRect().left - m.l) / w)));
    svg.addEventListener("pointerleave", hide); svg.addEventListener("blur", hide);
    svg.addEventListener("keydown", e => { const k = { ArrowLeft: at - 1, ArrowRight: at + 1 }[e.key]; if (k != null) { e.preventDefault(); show(k); } });
    box.replaceChildren(svg, tip);
  });
  return box;
}

/* Contributions signées en pb : barres depuis un zéro commun, puis le total. */
export function contributions(items, label) {
  const top = Math.max(.5, ...items.map(x => Math.abs(x.bp)));
  return h("div", { class: "parts", role: "list", "aria-label": label }, items.map(x => {
    const w = Math.abs(x.bp) / top * 50;
    return h("div", { class: "part" + (x.total ? " total" : ""), role: "listitem" }, h("div", {}, x.name, x.note && h("small", {}, x.note)),
      h("div", { class: "track", "aria-hidden": "true" }, Math.abs(x.bp) >= .05 && h("i", { style: `left:${x.bp < 0 ? 50 - w : 50}%;width:max(${w}%,2px)` })), h("span", { class: "r num" }, sbp(x.bp, 1)));
  }));
}

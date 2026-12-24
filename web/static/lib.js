// Petits outils : DOM sans innerHTML, formats selon la langue, appels à l'API.
import { has, lang, locale, t } from "./i18n.js";

const SVG = "http://www.w3.org/2000/svg";
const put = (el, attrs, kids) => {
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "style") el.style.cssText = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat(3)) if (c != null && c !== false) el.append(c);
  return el;
};
export const h = (tag, attrs, ...kids) => put(document.createElement(tag), attrs, kids);
export const s = (tag, attrs, ...kids) => put(document.createElementNS(SVG, tag), attrs, kids);

const nb = "\u00a0";
export const dash = "–";
const nf = (min, max = min) => new Intl.NumberFormat(locale(), { minimumFractionDigits: min, maximumFractionDigits: max });
export const num = (v, d = 1) => v == null ? dash : nf(d).format(v).replace("-", "−");
const gap = () => lang === "fr" ? nb : "";   // « 4,17 % » mais « 4.17% »
export const rate = (v, d = 2) => v == null ? dash : num(v, d) + gap() + "%";
// Une prévision arrondie au pb s'écrit avec 2 décimales ; la troisième n'apparaît que si elle porte une information.
export const fcst = v => rate(v, v != null && Math.abs(v * 100 - Math.round(v * 100)) > .011 ? 3 : 2);
export const pval = v => v == null ? dash : v < 1e-4 ? `<${nb}${num(1e-4, 4)}` : num(v, v < .001 ? 4 : 3);
export const bp = (v, d = 1) => v == null ? dash : num(Math.abs(v) < 0.5 * 10 ** -d ? 0 : v, d) + nb + t("unit.bp");
export const sbp = (v, d = 1) => v == null ? dash : (Math.abs(v) < 0.5 * 10 ** -d ? "" : v > 0 ? "+" : "") + bp(v, d);
export const pct = (v, d = 0) => rate(v, d);
export const share = v => (v > 0 && v < .005 ? "<" + nb + "1" : v < 1 && v > .995 ? ">" + nb + "99" : num(v * 100, 0)) + gap() + "%";
export const int = v => v == null ? dash : nf(0).format(v);
export const bn = (v, d = 1) => v == null ? dash : lang === "fr" ? `${num(v, d)}${nb}Md$` : `${v < 0 ? "−" : ""}$${num(Math.abs(v), d)}bn`;

// Une date de fixing est un jour, pas un instant : toujours lue en UTC pour ne jamais glisser d'un jour.
const first = x => lang === "fr" ? x.replace(/(^|\s)1(?= )/, "$11er") : x;
const D = (iso, o) => first(new Intl.DateTimeFormat(locale(), { timeZone: "UTC", ...o }).format(new Date(iso.slice(0, 10) + "T00:00:00Z")));
export const dayLong = iso => D(iso, { weekday: "long", day: "numeric", month: "long", year: "numeric" });
export const dayMid = iso => D(iso, { weekday: "long", day: "numeric", month: "long" });
export const day = iso => iso ? D(iso, { day: "numeric", month: "short", year: "numeric" }) : dash;
export const dayTiny = iso => D(iso, { day: "numeric", month: "short" });
export const month = iso => D(iso, { month: "short", year: "numeric" });
export const year = iso => iso.slice(0, 4);
// 0 = lundi ; le 5 janvier 2026 en est un.
export const weekday = k => new Intl.DateTimeFormat(locale(), { weekday: "long", timeZone: "UTC" }).format(new Date(Date.UTC(2026, 0, 5 + k)));
const clockIn = (iso, timeZone) => lang === "fr"
  ? new Intl.DateTimeFormat("fr-FR", { hour: "2-digit", minute: "2-digit", hourCycle: "h23", timeZone }).format(new Date(iso)).replace(":", "h").replace(/^0/, "")
  : new Intl.DateTimeFormat("en-US", { hour: "numeric", minute: "2-digit", timeZone }).format(new Date(iso)).replace(/\s/g, nb);
export const hourNY = iso => clockIn(iso, "America/New_York");
export const hourHere = iso => clockIn(iso);
export const sameClock = iso => hourNY(iso) === hourHere(iso);
const stampIn = (iso, timeZone) => iso ? t("time.at", { day: first(new Intl.DateTimeFormat(locale(), { day: "numeric", month: "short", timeZone }).format(new Date(iso))), hour: clockIn(iso, timeZone) }) : dash;
export const stamp = iso => stampIn(iso);
export const stampNY = iso => stampIn(iso, "America/New_York");
export const ago = (iso, now) => {
  const m = Math.max(0, Math.round((new Date(now) - new Date(iso)) / 60000));
  return m < 1 ? t("time.now") : m < 60 ? t("time.minutes", { n: m }) : m < 48 * 60 ? t("time.hours", { n: Math.round(m / 60) }) : t("time.days", { n: Math.round(m / 1440) });
};

// Une erreur porte une clé et ses paramètres : elle s'écrit dans la langue du moment, même après un changement.
export class ApiError extends Error {
  constructor(key, params) { super(key); this.key = key; this.params = params; }
}
export const errorText = e => e instanceof ApiError ? t(e.key, e.params) : e.message;
/* Version publiée sans serveur (web/publish.py) : chaque réponse est un fichier, recalculé à chaque passage du robot. */
export const STATIC = !!document.querySelector('meta[name="sofr-static"]');
const fileOf = path => {
  const [name, query = ""] = path.split("?"), method = new URLSearchParams(query).get("method");
  return `api/${name}${method ? "/" + encodeURIComponent(method) : ""}.json`;
};
// Le fichier date du dernier passage : l'heure et l'étape du jour sont celles du visiteur.
function live(body, path) {
  const days = Number(new URLSearchParams(path.split("?")[1] || "").get("days"));
  if (path.startsWith("history") && days) {
    const cut = o => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, Array.isArray(v) ? v.slice(-days) : v && typeof v === "object" ? cut(v) : v]));
    return cut(body);
  }
  if (body?.now) body.now = new Date().toISOString();
  const st = body?.status;
  if (st) {
    const now = Date.now();
    for (const x of st.steps) x.due = now >= new Date(x.at);
    if (now >= new Date(st.publication_at)) { st.phase = "overdue"; st.missing_fixings = Math.max(1, st.missing_fixings); }
  }
  return body;
}
/* Atelier sans serveur : le calcul se fait dans un fil séparé, la page reste fluide. */
export const trainHere = cfg => new Promise((ok, fail) => {
  const w = new Worker(new URL("train.js", import.meta.url), { type: "module" }), end = f => x => { w.terminate(); f(x); };
  w.onmessage = ({ data }) => data.error ? end(fail)(new ApiError(data.error)) : end(ok)(data.result);
  w.onerror = () => end(fail)(new ApiError("error.failed"));
  w.postMessage({ url: new URL("api/panel.json", document.baseURI).href, cfg });
});
export async function api(path, options) {
  let r;
  try { r = await (STATIC ? fetch(fileOf(path), { cache: "no-cache" }) : fetch("api/" + path, options)); } catch { throw new ApiError("error.offline"); }
  const body = await r.json().catch(() => null);
  if (!r.ok) {
    const { code, ...params } = body?.detail || {};
    throw code && has("error." + code) ? new ApiError("error." + code, params) : new ApiError("error.http", { status: String(r.status) });
  }
  return STATIC ? live(body, path) : body;
}

const ICONS = {
  ok: "M2 8.5 6 12.5 14 3.5", warn: "M8 1.5 15 14H1ZM8 6v3.5M8 11.6v.4", bad: "M3 3l10 10M13 3 3 13", wait: "M8 1.5a6.5 6.5 0 1 0 .01 0M8 4.5V8l2.5 2",
  up: "M8 14V3M3 8l5-5 5 5", down: "M8 2v11M3 8l5 5 5-5", flat: "M2 6h12M2 10.5h12",
};
export const icon = name => s("svg", { viewBox: "0 0 16 16", "aria-hidden": "true", fill: "none", stroke: "currentColor", "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, s("path", { d: ICONS[name] }));
export const state = (kind, text) => h("span", { class: `state ${{ ok: "ok", warn: "warn", bad: "bad", wait: "mute" }[kind]}` }, icon(kind), text);
export const SENSES = ["down", "stable", "up"];
const SHAPE = { up: "up", stable: "flat", down: "down" };
export const senseIcon = k => icon(SHAPE[k]);
export const senseAt = d => SENSES[d + 1];   // -1, 0, 1

export function segmented(label, options, value, onchange) {
  const box = h("div", { class: "seg", role: "group", "aria-label": label });
  options.forEach(([v, text]) => box.append(h("button", { type: "button", "aria-pressed": String(v === value), onclick: e => {
    for (const b of box.children) b.setAttribute("aria-pressed", String(b === e.currentTarget));
    onchange(v);
  } }, text)));
  return box;
}
export const table = (heads, rows, cls) => h("div", { class: "scroll" }, h("table", { class: cls },
  h("thead", {}, h("tr", {}, heads.map(([t, r]) => h("th", { scope: "col", class: r && "r" }, t)))),
  h("tbody", {}, rows.map(r => h("tr", {}, r.map((c, i) => h(i ? "td" : "th", { scope: i ? null : "row", class: heads[i][1] && "r", "data-l": i && heads[i][0] }, h("div", {}, c ?? dash))))))));

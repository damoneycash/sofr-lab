// Langue du site. Les textes sont dans i18n/fr.json et i18n/en.json (mêmes clés) ; ceux des méthodes dans i18n/content.en.json.
const LOCALE = { fr: "fr-FR", en: "en-US" }, cache = {};
export let lang = document.documentElement.lang === "en" ? "en" : "fr";
export const locale = () => LOCALE[lang];
let dict = {}, content = null, rules;

const load = async file => cache[file] ??= await fetch(`static/i18n/${file}.json`).then(r => { if (!r.ok) throw new Error(`${file} : HTTP ${r.status}`); return r.json(); });

export async function setLang(next) {
  const [d, c] = await Promise.all([load(next), next === "en" ? load("content.en") : null]);
  dict = d; content = c; lang = next; rules = new Intl.PluralRules(LOCALE[next]);
  document.documentElement.lang = next;
}

const int = n => new Intl.NumberFormat(LOCALE[lang], { maximumFractionDigits: 0 }).format(n);
const find = (key, p) => { const v = dict[key]; return v == null ? key : typeof v === "string" ? v : v[rules.select(p?.n ?? 0) === "one" ? "one" : "other"]; };
export const has = key => key in dict;
// Texte simple : {nom} est remplacé ; un nombre brut est écrit au format de la langue.
export const t = (key, p = {}) => find(key, p).replace(/\{(\w+)\}/g, (m, k) => p[k] == null ? m : typeof p[k] === "number" ? int(p[k]) : p[k]);
// Même chose avec des éléments (liens) au milieu de la phrase : renvoie une liste de morceaux.
export const rich = (key, p = {}) => find(key, p).split(/(\{\w+\})/).filter(Boolean).map(x => { const k = x.match(/^\{(\w+)\}$/)?.[1]; return k && p[k] != null ? typeof p[k] === "number" ? int(p[k]) : p[k] : x; });

/* Textes écrits en français dans les fichiers de résultats. Sans traduction à jour, le français s'affiche et le dit. */
const french = text => { const el = document.createElement("span"); el.lang = "fr"; el.textContent = text; const tag = document.createElement("small"); tag.lang = "en"; tag.className = "untranslated"; tag.textContent = ` (${dict["app.source_language"]})`; const box = document.createElement("span"); box.append(el, tag); return box; };
const own = (o, k) => o && Object.hasOwn(o, k) ? o[k] : undefined;
export const labelOf = m => lang === "fr" ? m.label : own(content.methods, m.name)?.label.en ?? `${m.label} (${dict["app.source_language"]})`;
export const familyOf = f => lang === "fr" ? f : own(content.families, f) ?? `${f} (${dict["app.source_language"]})`;
export function fieldOf(m, key) {   // description, notes
  const text = m[key];
  if (!text || lang === "fr") return text;
  const x = own(content.methods, m.name)?.[key];
  return x && x.fr === text ? x.en : french(text);
}
export const textOf = (fr, en) => !fr || lang === "fr" ? fr : en || own(content.texts, fr) || french(fr);   // avis et résumé du bilan

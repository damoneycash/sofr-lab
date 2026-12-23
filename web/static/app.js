import { h, api, ago, errorText, STATIC } from "./lib.js";
import { lang, setLang, t } from "./i18n.js";
import * as views from "./views.js";

const main = document.getElementById("contenu"), fresh = document.getElementById("fresh"), themeBtn = document.getElementById("theme"), root = document.documentElement;
const TITLES = { "": "nav.home", methodes: "nav.methods", suivi: "nav.journal", donnees: "nav.data", atelier: "nav.workshop" };

const isDark = () => root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
const themeText = () => { themeBtn.textContent = t(isDark() ? "app.theme_light" : "app.theme_dark"); };
themeBtn.addEventListener("click", () => { root.dataset.theme = isDark() ? "light" : "dark"; try { localStorage.setItem("theme", root.dataset.theme); } catch { /* stockage bloqué */ } themeText(); });
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", themeText);

/* Langue : seule la page en cours est redessinée. Réglages, essai de l'atelier, volets ouverts et position sont gardés. */
const langBtns = [...document.querySelectorAll("[data-lang]")];
function frame() {   // tout ce qui est écrit dans index.html
  for (const el of document.querySelectorAll("[data-i18n]")) el.textContent = t(el.dataset.i18n);
  for (const el of document.querySelectorAll("[data-i18n-label]")) el.setAttribute("aria-label", t(el.dataset.i18nLabel));
  for (const el of document.querySelectorAll("[data-i18n-content]")) el.setAttribute("content", t(el.dataset.i18nContent));
  for (const b of langBtns) b.setAttribute("aria-pressed", String(b.dataset.lang === lang));
  themeText();
}
let langTurn = 0;
for (const b of langBtns) b.addEventListener("click", async () => {
  const mine = ++langTurn, next = b.dataset.lang;
  try { localStorage.setItem("lang", next); } catch { /* stockage bloqué */ }
  if (next === lang) return;
  try { await setLang(next); } catch { return; }   // textes injoignables : on garde la langue actuelle
  if (mine !== langTurn) return;
  frame();
  const y = scrollY, open = [...main.querySelectorAll("details")].map(d => d.open);
  main.style.minHeight = main.offsetHeight + "px";
  await route({ keep: true });
  main.querySelectorAll("details").forEach((d, i) => { if (i < open.length) d.open = open[i]; });
  // Les graphiques se dessinent après leur insertion : on attend qu'ils aient leur hauteur.
  requestAnimationFrame(() => requestAnimationFrame(() => { main.style.minHeight = ""; scrollTo(0, y); }));
});

if (STATIC) document.querySelector('.top nav a[href="#/atelier"]')?.remove();   // l'atelier a besoin d'un serveur

let seen = "", turn = 0;
const stampOf = S => JSON.stringify([S.generated_at, S.status?.phase, S.status?.stage, S.status?.steps?.map(x => x.due), S.problem, S.forecast?.methods?.length, S.sources.map(x => x.level)]);
const age = S => { fresh.textContent = S.generated_at ? t(S.refreshing ? "app.computed_refreshing" : "app.computed", { ago: ago(S.generated_at, S.now) }) : ""; };

async function home(mine) {
  const S = await api("state");
  if (mine !== turn) return;
  age(S);
  if (stampOf(S) !== seen) { seen = stampOf(S); const el = h("div", {}); main.replaceChildren(el); await views.home(el, S); }
}

/* keep : même page dans une autre langue ; l'ancienne reste visible jusqu'à ce que la nouvelle soit prête. */
async function route({ first, keep } = {}) {
  const mine = ++turn, [page = "", arg] = location.hash.replace(/^#\/?/, "").split("/");
  seen = "";
  document.title = page ? `${t(TITLES[page] || "app.not_found")} | SOFR Lab` : "SOFR Lab";
  for (const a of document.querySelectorAll(".top nav a")) a.getAttribute("href") === "#/" + page ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current");
  const el = h("div", {}, h("p", { class: "loading" }, t("app.loading")));
  if (!keep) { views.reset(); main.replaceChildren(el); }
  if (!first && !keep) { scrollTo(0, 0); main.focus({ preventScroll: true }); }
  try {
    if (page === "") await home(mine);
    else if (page === "methodes") await (arg ? views.method(el, decodeURIComponent(arg)) : views.methods(el));
    else if (page === "suivi") await views.journal(el);
    else if (page === "donnees") await views.data(el);
    else if (page === "atelier" && !STATIC) await views.workshop(el);
    else el.replaceChildren(h("h1", {}, t("app.not_found")), h("p", { class: "lead" }, h("a", { href: "#/" }, t("app.back_home"))));
    if (page) api("state").then(age).catch(() => {});
  } catch (e) { if (mine === turn) { el.replaceChildren(h("h1", {}, t("app.cannot_show")), h("p", { class: "lead" }, errorText(e))); main.replaceChildren(el); } }
  if (keep && page && mine === turn) main.replaceChildren(el);
}
addEventListener("hashchange", () => route());
document.querySelector(".skip").addEventListener("click", e => { e.preventDefault(); main.focus(); });
setInterval(() => { if (!document.hidden && !location.hash.replace(/^#\/?/, "")) home(turn).catch(() => { fresh.textContent = t("app.lost"); }); }, 60000);
document.addEventListener("visibilitychange", () => { if (!document.hidden && !location.hash.replace(/^#\/?/, "")) home(turn).catch(() => {}); });

try { await setLang(lang); } catch { try { await setLang("fr"); } catch { /* le serveur ne répond pas : route() l'affichera avec les clés */ } }
frame();
document.documentElement.classList.remove("boot");
route({ first: true });

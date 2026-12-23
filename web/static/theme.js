// Exécuté avant le premier affichage : évite un éclair de l'autre thème ou de l'autre langue.
(() => {
  const root = document.documentElement, read = k => { try { return localStorage.getItem(k); } catch { return null; } };
  const theme = read("theme"), saved = read("lang");
  if (theme === "light" || theme === "dark") root.dataset.theme = theme;
  const known = l => l === "fr" || l === "en";
  // Première visite : anglais. Ensuite, le choix du visiteur.
  root.lang = known(saved) ? saved : "en";
  if (root.lang !== "fr") root.classList.add("boot");
})();

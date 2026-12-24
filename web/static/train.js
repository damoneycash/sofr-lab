/* Entraînement dans le navigateur, pour la version publiée sans serveur.
   Même protocole que sofr_lab/evaluation.py et mêmes modèles que web/workshop.py ; tests/test_train_js.py compare les deux. */
const STRENGTH = { faible: 0, moyenne: 1, forte: 2 }, SPANS = { valid: ["2022-01-03", "2025-02-19"], test: ["2025-02-20", "2026-11-10"] };
const mean = a => { let s = 0; for (const v of a) s += v; return s / a.length; };
const sorted = a => Float64Array.from(a).sort();
const quantile = (s, q) => { const p = q * (s.length - 1), i = Math.floor(p); return s[i] + (p - i) * ((s[i + 1] ?? s[i]) - s[i]); };   // s trié
const median = a => quantile(sorted(a), .5);
const round = (v, d) => Number.isFinite(v) ? Math.round(v * 10 ** d) / 10 ** d : null;

/* ---------- Modèles linéaires ---------- */
function solve(A, b, p) {   // Cholesky ; A symétrique, stockée par lignes
  const L = new Float64Array(p * p), x = new Float64Array(p);
  for (let i = 0; i < p; i++) for (let j = 0; j <= i; j++) {
    let s = A[i * p + j];
    for (let k = 0; k < j; k++) s -= L[i * p + k] * L[j * p + k];
    L[i * p + j] = i === j ? Math.sqrt(Math.max(s, 1e-12)) : s / L[j * p + j];
  }
  for (let i = 0; i < p; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= L[i * p + k] * x[k]; x[i] = s / L[i * p + i]; }
  for (let i = p - 1; i >= 0; i--) { let s = x[i]; for (let k = i + 1; k < p; k++) s -= L[k * p + i] * x[k]; x[i] = s / L[i * p + i]; }
  return x;
}
/* Moindres carrés pondérés ; la constante (dernière colonne) n'est pas pénalisée.
   D'un appel à l'autre, seuls les jours dont le poids a changé sont recalculés. */
function weightedSolver(Z, y) {
  const p = Z.length, q = p + 1, n = y.length, A = new Float64Array(q * q), b = new Float64Array(q), old = new Float64Array(n), X = new Float64Array(n * q);
  for (let r = 0; r < n; r++) { for (let j = 0; j < p; j++) X[r * q + j] = Z[j][r]; X[r * q + p] = 1; }
  return (w, alpha) => {
    for (let r = 0; r < n; r++) {
      const d = w[r] - old[r], o = r * q;
      if (Math.abs(d) < 1e-9) continue;
      old[r] = w[r];
      for (let i = 0; i < q; i++) {
        const v = d * X[o + i];
        if (!v) continue;
        b[i] += v * y[r];
        for (let j = 0, a = i * q; j <= i; j++) A[a + j] += v * X[o + j];
      }
    }
    const P = A.slice();
    for (let i = 0; i < p; i++) P[i * q + i] += alpha;
    return solve(P, b, q);
  };
}
function linear(kind, k, X, y) {
  const n = y.length, scale = X.map(c => {
    let m = 0, seen = 0;
    for (const v of c) if (v === v) { m += v; seen++; }
    m = seen ? m / seen : 0;
    let s = 0;
    for (const v of c) if (v === v) s += (v - m) ** 2;
    s /= n;
    return [m, s <= n * 2.2e-16 * s + (n * m * 2.2e-16) ** 2 ? 1 : Math.sqrt(s)];
  });
  const std = X => X.map((c, j) => Float64Array.from(c, v => v === v ? (v - scale[j][0]) / scale[j][1] : 0));
  const apply = (Z, w) => { const o = new Float64Array(Z[0].length).fill(w[Z.length]); Z.forEach((c, j) => { for (let i = 0; i < o.length; i++) o[i] += w[j] * c[i]; }); return o; };
  const Z = std(X), weighted = weightedSolver(Z, y);
  let w = weighted(new Float64Array(n).fill(1), kind === "ridge" ? [10, 300, 3000][k] : 1e-6);
  if (kind === "huber") {   // même critère que HuberRegressor, minimisé par repondérations successives
    const alpha = [.1, 10, 100][k], eps = 1.35;
    let sigma = Math.max(1e-6, 1.4826 * median(apply(Z, w).map((v, i) => Math.abs(y[i] - v))));
    for (let it = 0; it < 150; it++) {
      const r = apply(Z, w).map((v, i) => Math.abs(y[i] - v));
      for (let j = 0; j < 30; j++) {
        let inside = 0, out = 0;
        for (const v of r) v <= eps * sigma ? inside += v * v : out++;
        const den = n - out * eps * eps, next = den > 0 ? Math.sqrt(inside / den) : sigma * 1.5, moved = Math.abs(next - sigma) / sigma;
        sigma = Math.max(1e-6, next);
        if (moved < 1e-10) break;
      }
      const old = w;
      w = weighted(r.map(v => v <= eps * sigma ? 1 : eps * sigma / v), alpha * sigma);
      if (w.every((v, i) => Math.abs(v - old[i]) < 1e-5)) break;
    }
  }
  return X => apply(std(X), w);
}

/* ---------- Arbres boostés : perte absolue, 80 arbres de profondeur 3 ---------- */
const MISSING = 255;
function thresholds(col) {
  const s = sorted(col.filter(v => v === v)), n = s.length, u = s.filter((v, i) => !i || v !== s[i - 1]);
  if (u.length < 2) return [];
  if (u.length <= 255) return Array.from({ length: u.length - 1 }, (_, i) => (u[i] + u[i + 1]) / 2);
  const out = [];
  for (let k = 1; k < 255; k++) {   // quantiles « averaged_inverted_cdf »
    const g = n * k / 255, j = Math.floor(g + 1e-9), v = Math.abs(g - j) < 1e-9 ? (s[j - 1] + s[j]) / 2 : s[j];
    if (v !== out.at(-1)) out.push(v);
  }
  return out;
}
function trees(k, X, y) {
  const minLeaf = [15, 30, 60][k], l2 = [0, 5, 30][k], rate = .06, n = y.length;
  const cuts = X.map(c => thresholds(Array.from(c)));
  const holes = X.map(c => c.some(v => v !== v));
  const bins = X.map((c, f) => Uint8Array.from(c, v => {
    if (v !== v) return MISSING;
    let a = 0, b = cuts[f].length;
    while (a < b) { const m = (a + b - 1) >> 1; v <= cuts[f][m] ? b = m : a = m + 1; }
    return a;
  }));
  const base = median(y), raw = new Float64Array(n).fill(base), grad = new Float64Array(n), G = new Float64Array(256), N = new Int32Array(256), forest = [];
  // Même écriture que scikit-learn : à gain égal, l'arrondi doit départager les coupures de la même façon.
  const loss = (g, h) => g * (-g / (h + l2 + 1e-15));
  function best(idx, sum) {
    const total = idx.length, here = loss(sum, total);
    let top = { gain: 0 };
    for (let f = 0; f < X.length; f++) {
      const last = cuts[f].length, b = bins[f];   // classes 0..last
      if (!last && !holes[f]) continue;
      G.fill(0); N.fill(0);
      for (const i of idx) { G[b[i]] += grad[i]; N[b[i]]++; }
      let g = 0, c = 0;
      for (let i = 0; i < last + (holes[f] ? 1 : 0); i++) {   // valeurs manquantes à droite
        g += G[i]; c += N[i];
        if (c < minLeaf) continue;
        if (total - c < minLeaf) break;
        const gain = here - loss(g, c) - loss(sum - g, total - c);
        if (gain > top.gain) top = { gain, f, bin: i, cut: i < last ? cuts[f][i] : Infinity, left: false, g, c };
      }
      if (!holes[f]) continue;
      g = 0; c = 0;
      for (let i = last - 1; i >= 0; i--) {   // valeurs manquantes à gauche
        g += G[i + 1]; c += N[i + 1];
        if (c < minLeaf) continue;
        if (total - c < minLeaf) break;
        const gain = here - loss(sum - g, total - c) - loss(g, c);
        if (gain > top.gain) top = { gain, f, bin: i, cut: cuts[f][i], left: true, g: sum - g, c: total - c };
      }
    }
    return top;
  }
  function grow(idx, sum, depth) {
    const s = depth < 3 && idx.length >= 2 * minLeaf ? best(idx, sum) : { gain: 0 };
    if (!(s.gain > 0)) {
      const value = rate * median(idx.map(i => y[i] - raw[i]));
      return { value, idx };
    }
    const L = [], R = [], b = bins[s.f];
    for (const i of idx) (b[i] === MISSING ? s.left : b[i] <= s.bin) ? L.push(i) : R.push(i);
    return { f: s.f, cut: s.cut, missLeft: holes[s.f] ? s.left : L.length > R.length, L: grow(L, s.g, depth + 1), R: grow(R, sum - s.g, depth + 1) };
  }
  const settle = t => { if (t.idx) { for (const i of t.idx) raw[i] += t.value; delete t.idx; } else { settle(t.L); settle(t.R); } };
  const all = Array.from({ length: n }, (_, i) => i);
  for (let m = 0; m < 80; m++) {
    let sum = 0;
    for (let i = 0; i < n; i++) sum += grad[i] = raw[i] > y[i] ? 1 : -1;
    const t = grow(all, sum, 0);
    settle(t); forest.push(t);
  }
  return X => Float64Array.from(X[0], (_, i) => {
    let v = base;
    for (let t of forest) {
      while (t.value === undefined) { const x = X[t.f][i]; t = (x !== x ? t.missLeft : x <= t.cut) ? t.L : t.R; }
      v += t.value;
    }
    return v;
  });
}

/* ---------- Évaluation ---------- */
function betaInc(a, b, x) {   // fraction continue de Lentz
  const lg = z => { let s = 1.000000000190015, y = z; for (const c of [76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155, .001208650973866179, -.000005395239384953]) s += c / ++y; return -(z + 5.5) + (z + .5) * Math.log(z + 5.5) + Math.log(2.5066282746310005 * s / z); };
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  if (x > (a + 1) / (a + b + 2)) return 1 - betaInc(b, a, 1 - x);
  let c = 1, d = 1 / (1 - (a + b) * x / (a + 1)), h = d;
  for (let m = 1; m < 300; m++) {
    let e = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m));
    d = 1 / (1 + e * d); c = 1 + e / c; h *= d * c;
    e = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1));
    d = 1 / (1 + e * d); c = 1 + e / c; h *= d * c;
    if (Math.abs(d * c - 1) < 1e-12) break;
  }
  return Math.exp(lg(a + b) - lg(a) - lg(b) + a * Math.log(x) + b * Math.log(1 - x)) * h / a;
}
function dieboldMariano(a, b) {   // gain > 0 : a meilleur que b ; variance de Newey-West
  const n = a.length, d = a.map((v, i) => b[i] - v), m = mean(d), e = d.map(v => v - m);
  let v = 0;
  for (let k = 0; k <= Math.min(5, n - 1); k++) { let s = 0; for (let i = k; i < n; i++) s += e[i] * e[i - k]; v += (k ? 2 * (1 - k / 6) : 1) * s / n; }
  if (v <= 0) return [m, NaN];
  const t2 = m * m / (v / n);
  return [m, betaInc((n - 1) / 2, .5, (n - 1) / (n - 1 + t2))];
}
const sense = bp => { const v = Math.round(bp * 1e6) / 1e6; return v >= .5 ? 1 : v <= -.5 ? -1 : 0; };
function metrics(R) {
  const e = R.map(r => (r.pred - r.actual) * 100), ae = e.map(Math.abs), naive = R.map(r => Math.abs(r.prev - r.actual) * 100), anch = R.map(r => Math.abs(r.anchor - r.actual) * 100);
  const da = R.map(r => sense((r.actual - r.prev) * 100)), dp = R.map(r => sense((r.pred - r.prev) * 100)), share = (rows, ok) => rows.length ? 100 * rows.filter(ok).length / rows.length : NaN;
  const ix = R.map((_, i) => i), moves = ix.filter(i => da[i]), [g1, p1] = dieboldMariano(ae, naive), [g2, p2] = dieboldMariano(ae, anch);
  const m = {
    mae: mean(ae), rmse: Math.sqrt(mean(e.map(v => v * v))), medae: median(ae), p90: quantile(sorted(ae), .9), bias: mean(e), mae_persistence: mean(naive), mae_anchor: mean(anch),
    gain_vs_persistence: g1, p_vs_persistence: p1, gain_vs_anchor: g2, p_vs_anchor: p2, skill_pct: 100 * (1 - mean(ae) / mean(naive)), within_1bp: share(ae, v => v <= 1),
    dir_acc: share(ix, i => da[i] === dp[i]), dir_bal_acc: mean([-1, 0, 1].map(k => ix.filter(i => da[i] === k)).filter(r => r.length).map(r => share(r, i => dp[i] === da[i]))),
    sign_acc_on_moves: share(moves, i => Math.sign(R[i].pred - R[i].prev) === da[i]), cover80: share(R, r => r.actual >= r.lo - 1e-9 && r.actual <= r.hi + 1e-9), width80: 100 * mean(R.map(r => r.hi - r.lo)),
    interval_score: 100 * mean(R.map(r => r.hi - r.lo + 10 * (Math.max(r.lo - r.actual, 0) + Math.max(r.actual - r.hi, 0)))),
  };
  return { n: R.length, ...Object.fromEntries(Object.entries(m).map(([k, v]) => [k, round(v, 4)])) };
}

/* data : colonnes du panel (web/workshop.py, dataset) ; cfg : réglages du visiteur. */
export function train(data, cfg) {
  const num = a => Float64Array.from(a, v => v ?? NaN), names = cfg.groups.flatMap(g => data.groups[g]), all = names.map(c => num(data.columns[c]));
  const target = num(data.target), anchor = num(data.anchor), gap = num(data.y), change = num(data.change), k = STRENGTH[cfg.regularisation];
  const known = data.date.map((_, i) => i).filter(i => target[i] === target[i] && anchor[i] === anchor[i]), pick = rows => all.map(c => Float64Array.from(rows, i => c[i]));
  const learn = rows => { const y = Float64Array.from(rows, i => Math.min(15, Math.max(-15, gap[i]))); return cfg.model === "trees" ? trees(k, pick(rows), y) : linear(cfg.model, k, pick(rows), y); };
  function fit(rows) {   // rows : seulement des jours antérieurs aux jours à prévoir
    rows = rows.filter(i => gap[i] === gap[i]);
    if (cfg.years) rows = rows.slice(-252 * cfg.years);
    const cut = Math.max(rows.length - 125, rows.length >> 1), late = rows.slice(cut), guess = learn(rows.slice(0, cut))(pick(late));
    const res = sorted(late.map((i, j) => gap[i] - guess[j])), lo = quantile(res, .1), hi = quantile(res, .9), model = learn(rows);
    return rows => Array.from(model(pick(rows)), (b, j) => ({ pred: anchor[rows[j]] + b / 100, lo: anchor[rows[j]] + Math.min(b + lo, b) / 100, hi: anchor[rows[j]] + Math.max(b + hi, b) / 100 }));
  }
  const every = cfg.model === "ridge" ? 21 : 63, out = { config: cfg, windows: {}, replay: { date: [], window: [], gain_cum_bp: [] } };
  let cum = 0;
  for (const [w, [start, end]] of Object.entries(SPANS)) {
    const from = known.findIndex(i => data.date[i] >= start), days = known.filter(i => data.date[i] >= start && data.date[i] <= end), R = [];
    for (let i = 0; i < days.length; i += every) {
      const rows = days.slice(i, i + every);
      fit(known.slice(0, from + i))(rows).forEach((q, j) => { const d = rows[j]; R.push({ ...q, actual: target[d], anchor: anchor[d], prev: Math.round((target[d] - change[d] / 100) * 1e6) / 1e6 }); });
    }
    out.windows[w] = metrics(R);
    R.forEach((r, j) => { cum += (Math.abs(r.anchor - r.actual) - Math.abs(r.pred - r.actual)) * 100; out.replay.date.push(data.date[days[j]]); out.replay.window.push(w); out.replay.gain_cum_bp.push(round(cum, 3)); });
  }
  const next = data.date.length - 1;
  if (target[next] !== target[next]) {
    const [q] = fit(known)([next]);
    out.forecast = { target_date: data.date[next], prev: target[known.at(-1)], pred: round(q.pred, 5), lo: round(q.lo, 5), hi: round(q.hi, 5) };
  }
  return out;
}

if (typeof WorkerGlobalScope !== "undefined" && self instanceof WorkerGlobalScope) self.onmessage = async ({ data: { url, cfg } }) => {
  try {
    const r = await fetch(url, { cache: "no-cache" }).catch(() => null);
    if (!r?.ok) return self.postMessage({ error: "error.offline" });
    self.postMessage({ result: train(await r.json(), cfg) });
  } catch (e) { console.error(e); self.postMessage({ error: "error.failed" }); }
};

// Minimal LightGBM evaluator for the compact JSON exported by src/models/compact_trees.py.
export function rawScores(model, x) {
  const k = model.num_class, out = new Array(k).fill(0);
  model.trees.forEach((tr, i) => {
    let n = tr.root;
    while (n >= 0) n = x[tr.f[n]] <= tr.t[n] ? tr.l[n] : tr.r[n];
    out[i % k] += tr.v[~n];
  });
  return out;
}
export function predictProba(model, x) {
  const s = rawScores(model, x);
  if (model.num_class === 1) return [1 / (1 + Math.exp(-s[0]))];
  const m = Math.max(...s), e = s.map(v => Math.exp(v - m)), z = e.reduce((a, b) => a + b, 0);
  return e.map(v => v / z);
}

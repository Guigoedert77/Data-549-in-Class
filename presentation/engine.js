// Cabin Voice engine: same cleaning + TF-IDF + VADER + meta + Logistic Regression as the Python app.
// Usage: const E = CabinEngine(model, vader); E.score(text, airline)
function CabinEngine(M, VADER) {
  const vocab = new Map(M.vocab.map((w, i) => [w, i]));
  const nV = M.vocab.length, META = ['vader_neg', 'vader_neu', 'vader_pos', 'vader_compound', 'n_words', 'n_exclamation', 'n_question', 'pct_upper'];
  const remove = new Set(M.remove), lemma = M.lemma;
  const punctRe = new RegExp('[' + M.punct.replace(/[\\\]\[\-^]/g, '\\$&') + ']', 'g');
  const FRIENDLY = { vader_compound: 'Overall tone (VADER)', vader_neg: 'Negative words (VADER)', vader_pos: 'Positive words (VADER)',
    vader_neu: 'Neutral words (VADER)', n_words: 'Tweet length', n_exclamation: 'Exclamation marks', n_question: 'Question marks', pct_upper: 'Capital letters' };
  const ENT = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ' };
  const unescape = s => s.replace(/&(#x[0-9a-f]+|#\d+|[a-z]+);/gi, (m, e) => e[0] === '#'
    ? String.fromCodePoint(e[1].toLowerCase() === 'x' ? parseInt(e.slice(2), 16) : parseInt(e.slice(1), 10)) : (ENT[e.toLowerCase()] ?? m));

  function cleanTweet(t) {
    t = unescape(t).toLowerCase().replace(/’/g, "'");
    t = t.replace(/can't|cannot/g, 'can not').replace(/https?:\/\/\S+|www\.\S+/g, ' ').replace(/@[\p{L}\p{N}_]+/gu, ' ').replace(/n't(?![\p{L}\p{N}_])/gu, ' not');
    return t;
  }
  function prepare(text, airline) {
    const clean = cleanTweet(text).replace(punctRe, ' ');
    const kept = clean.split(/\s+/).filter(w => w && !remove.has(w));
    const lem = kept.map(w => lemma[w] ?? w).join(' ');
    const c3 = lem.replace(/\p{Nd}+/gu, '').split(/\s+/).filter(Boolean).join(' ');
    const v = VADER(unescape(text));
    const letters = [...text].filter(ch => /\p{L}/u.test(ch));
    const meta = { vader_neg: v.neg, vader_neu: v.neu, vader_pos: v.pos, vader_compound: v.compound,
      n_words: clean.split(/\s+/).filter(Boolean).length, n_exclamation: (text.match(/!/g) || []).length,
      n_question: (text.match(/\?/g) || []).length, pct_upper: letters.filter(ch => /\p{Lu}/u.test(ch)).length / Math.max(1, letters.length) };
    return { c3, meta, airline };
  }
  function vectorize(p, metaOverride) {
    const x = new Map(); // sparse: index -> value
    const toks = p.c3.match(/[\p{L}\p{N}_]{2,}/gu) || [];
    const grams = toks.slice(); for (let i = 0; i + 1 < toks.length; i++) grams.push(toks[i] + ' ' + toks[i + 1]);
    const tf = new Map(); for (const g of grams) { const j = vocab.get(g); if (j !== undefined) tf.set(j, (tf.get(j) || 0) + 1); }
    let nrm = 0; for (const [j, c] of tf) { const v = (1 + Math.log(c)) * M.idf[j]; tf.set(j, v); nrm += v * v; }
    nrm = Math.sqrt(nrm) || 1; for (const [j, v] of tf) x.set(j, v / nrm);
    const meta = metaOverride || p.meta;
    META.forEach((k, i) => { const r = M.meta_max[i] - M.meta_min[i]; x.set(nV + i, Math.min(1, Math.max(0, (meta[k] - M.meta_min[i]) / (r || 1)))); });
    const a = M.airlines.indexOf(p.airline); if (a >= 0) x.set(nV + 8 + a, 1);
    return x;
  }
  function proba(x) {
    const z = M.coef.map((row, k) => { let s = M.intercept[k]; for (const [j, v] of x) s += row[j] * v; return s; });
    const mx = Math.max(...z), e = z.map(v => Math.exp(v - mx)), t = e.reduce((a, b) => a + b);
    return e.map(v => v / t);
  }
  const meanCoef = M.coef[0].map((_, j) => (M.coef[0][j] + M.coef[1][j] + M.coef[2][j]) / 3);
  function explain(p, x, k, top = 6) {
    const ref = vectorize(p, M.meta_means), out = [];
    for (const [j, v] of x) {
      if (j >= nV + 8) continue;
      const val = j >= nV ? v - ref.get(j) : v;
      const c = val * (M.coef[k][j] - meanCoef[j]);
      if (c !== 0) out.push({ label: j >= nV ? FRIENDLY[META[j - nV]] : '“' + M.vocab[j] + '”', value: c });
    }
    return out.sort((a, b) => Math.abs(b.value) - Math.abs(a.value)).slice(0, top);
  }
  function score(text, airline, withWhy) {
    const p = prepare(text, airline), x = vectorize(p), pr = proba(x);
    const k = pr.indexOf(Math.max(...pr));
    return { probs: Object.fromEntries(M.classes.map((c, i) => [c, pr[i]])), label: M.classes[k], conf: pr[k], clean: p.c3, meta: p.meta,
      why: withWhy ? explain(p, x, k) : null };
  }
  function topWords(cls, n = 12) {
    const k = M.classes.indexOf(cls), all = M.coef[k].map((v, j) => [j < nV ? M.vocab[j] : (j < nV + 8 ? FRIENDLY[META[j - nV]] : null), v]);
    return all.filter(d => d[0]).sort((a, b) => b[1] - a[1]).slice(0, n).map(([w, v]) => [w.replace('fuck', 'f*ck'), v]);
  }
  return { score, topWords, prepare };
}
if (typeof module !== 'undefined') module.exports = CabinEngine;

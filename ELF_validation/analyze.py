# -*- coding: utf-8 -*-
import json, sys
import numpy as np
from scipy import stats

fname = sys.argv[1] if len(sys.argv) > 1 else 'results_round2.json'
D = json.load(open(fname))
res = D['results']
methods = []
for r in res:
    if r['method'] not in methods: methods.append(r['method'])
by = {m: sorted([r for r in res if r['method'] == m], key=lambda r: r['seed']) for m in methods}

print(f"budget={D['budget']}  seeds per method: " + ", ".join(f"{m}:{len(by[m])}" for m in methods))
# drift-only metric: exclude cell 0 (12,0.20,0.40) which matches training distribution
for r in res:
    r['drift_mean'] = float(np.mean(r['test_cells'][1:]))
print("\n== summary (mean +/- std over seeds) ==")
print(f"{'method':12s} {'train_fit':>16s} {'test_mean':>16s} {'drift_mean':>16s} {'test_worst':>16s} {'cells':>6s} {'prop':>6s}")
for m in methods:
    rs = by[m]
    tf = [r['train_best_fit'] for r in rs if r['train_best_fit'] is not None]
    tm = [r['test_mean'] for r in rs]; tw = [r['test_worst'] for r in rs]
    dm = [r['drift_mean'] for r in rs]
    oc = [r['extra'].get('occupied_cells', '-') for r in rs]
    pf = [r['extra'].get('prop_fired', '-') for r in rs]
    f = lambda v: f"{np.mean(v):.4f}+/-{np.std(v):.4f}" if v else "-"
    print(f"{m:12s} {f(tf):>16s} {f(tm):>16s} {f(dm):>16s} {f(tw):>16s} {str(np.mean(oc)) if oc[0]!='-' else '-':>6s} {str(np.mean(pf)) if pf[0]!='-' else '-':>6s}")

if 'baseline' in by:
    base = {r['seed']: r for r in by['baseline']}
    print("\n== paired Wilcoxon vs baseline (test_mean / test_worst), n pairs ==")
    for m in methods:
        if m == 'baseline': continue
        pairs = [(base[r['seed']], r) for r in by[m] if r['seed'] in base]
        if len(pairs) < 5: continue
        for key in ('test_mean', 'drift_mean', 'test_worst'):
            x = np.array([b[key] for b, r in pairs]); y = np.array([r[key] for b, r in pairs])
            try:
                stat, p = stats.wilcoxon(x, y)
            except ValueError:
                p = float('nan')
            d = (y - x).mean()
            print(f"{m:12s} {key:11s} delta={d:+.4f} ({d/ x.mean()*100:+.2f}%) p={p:.4f} n={len(pairs)}")

print("\n== per drift-cell mean cost (rows: n, cv, tight) ==")
tm = D['test_matrix']
hdr = "cell(n,cv,tight)   " + "".join(f"{m:>12s}" for m in methods)
print(hdr)
for ci, (n, cv, tight) in enumerate(tm):
    row = f"({n:2d},{cv:.2f},{tight:.2f})  "
    for m in methods:
        vals = [r['test_cells'][ci] for r in by[m]]
        row += f"{np.mean(vals):12.4f}"
    print(row)

print("\n== baldwin credit-masking record (round1) ==")
try:
    D1 = json.load(open('results_round1.json'))
    for r in D1['results']:
        if r['method'] == 'baldwin':
            print(f"seed={r['seed']} pre_post_corr={r['extra']['pre_post_corr']:.3f} test_mean={r['test_mean']:.4f}")
except FileNotFoundError:
    pass
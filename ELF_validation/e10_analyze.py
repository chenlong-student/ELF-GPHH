# -*- coding: utf-8 -*-
"""E10 analysis: all numbers recomputed from results_e10_probe.jsonl.
Primary endpoint drift6 (cells 1..6, excluding train cell0 and ms-exposed
cell7); drift7 = pre-registered sensitivity. H1 family Holm = {ELF vs sap,
ELF vs sap_ow, ELF vs ms} on paired Wilcoxon. BF (Levene median-centered)
secondary family. HL effect size + 95% CI (Walsh averages, normal approx).
Per-(seed,cell) sign counts with two-sided binomial.
"""
import json
import math

import numpy as np
from scipy import stats

PRIMARY = ['e10_sap', 'e10_sap_ow', 'e10_ms']
REF = 'elf_core'


def load():
    recs = [json.loads(l) for l in open('results_e10_probe.jsonl')]
    by = {}
    for r in recs:
        by.setdefault(r['method'], {})[r['seed']] = r
    return by


def hl_ci(d, alpha=0.05):
    d = np.asarray(d, float)
    n = len(d)
    w = np.sort([(d[i] + d[j]) / 2 for i in range(n) for j in range(i, n)])
    M = len(w)
    point = float(np.median(w))
    z = stats.norm.ppf(1 - alpha / 2)
    k = int(round((M - z * math.sqrt(n * (n + 1) * (2 * n + 1) / 24)) / 2))
    k = max(1, min(k, M // 2))
    return point, float(w[k - 1]), float(w[M - k])


def holm(ps):
    order = np.argsort(ps)
    adj = [0.0] * len(ps)
    running = 0.0
    m = len(ps)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * ps[idx])
        adj[idx] = min(1.0, running)
    return adj


def paired(by, a, b, key):
    seeds = sorted(set(by[a]) & set(by[b]))
    da = np.array([by[a][s][key] for s in seeds])
    db = np.array([by[b][s][key] for s in seeds])
    d = da - db
    w = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    bf = stats.levene(da, db, center='median').pvalue
    hl, lo, hi = hl_ci(d)
    return {'n': len(seeds), 'mean_a': float(da.mean()), 'mean_b': float(db.mean()),
            'std_a': float(da.std(ddof=1)), 'std_b': float(db.std(ddof=1)),
            'rel_delta_pct': float((da.mean() - db.mean()) / db.mean() * 100),
            'wilcoxon_p': float(w), 'bf_p': float(bf),
            'hl': hl, 'hl_ci95': [lo, hi],
            'worst_a': float(da.max()), 'worst_b': float(db.max())}


def sign_counts(by, a, b, cells):
    seeds = sorted(set(by[a]) & set(by[b]))
    wins = tot = 0
    for s in seeds:
        ca, cb = by[a][s]['test_cells'], by[b][s]['test_cells']
        for c in cells:
            tot += 1
            if ca[c] < cb[c]:
                wins += 1
    p = stats.binomtest(wins, tot, 0.5).pvalue
    return {'wins_a': wins, 'total': tot, 'binom_p': float(p)}


def main():
    by = load()
    out = {'endpoint_primary': 'drift6', 'endpoint_sensitivity': 'drift7'}
    fam = [paired(by, REF, arm, 'drift6') for arm in PRIMARY]
    adj = holm([f['wilcoxon_p'] for f in fam])
    out['H1_family'] = {}
    for arm, f, p in zip(PRIMARY, fam, adj):
        f['holm_p'] = p
        f['sign6'] = sign_counts(by, REF, arm, list(range(1, 7)))
        f['sign7_sens'] = sign_counts(by, REF, arm, list(range(1, 8)))
        out['H1_family'][f'{REF}_vs_{arm}'] = f
    out['H1_sensitivity_drift7'] = {
        f'{REF}_vs_{arm}': paired(by, REF, arm, 'drift7') for arm in PRIMARY}
    if 'e10_knn' in by and 'e10_sap' in by:
        out['H3_knn_vs_sap'] = paired(by, 'e10_knn', 'e10_sap', 'drift6')
    if 'gp_b3' in by:
        out['supplementary_elf_vs_gp_b3'] = paired(by, REF, 'gp_b3', 'drift6')
        out['supplementary_elf_vs_gp_b3_drift7'] = paired(by, REF, 'gp_b3', 'drift7')
    out['descriptives'] = {
        m: {'n': len(by[m]),
            'drift6_mean': float(np.mean([r['drift6'] for r in by[m].values()])),
            'drift6_std': float(np.std([r['drift6'] for r in by[m].values()], ddof=1)),
            'drift6_worst': float(max(r['drift6'] for r in by[m].values())),
            'drift7_mean': float(np.mean([r['drift7'] for r in by[m].values()]))}
        for m in sorted(by)}
    out['code_shas'] = sorted({r['code_sha'] for rs in by.values() for r in rs.values()})
    json.dump(out, open('results_e10_stats.json', 'w'), indent=1)
    print(json.dumps(out['descriptives'], indent=1))
    for k, f in out['H1_family'].items():
        print(k, 'rel%', round(f['rel_delta_pct'], 2),
              'W', round(f['wilcoxon_p'], 4), 'Holm', round(f['holm_p'], 4),
              'BF', round(f['bf_p'], 4),
              'HL', round(f['hl'], 4), f['hl_ci95'],
              'sign6', f['sign6']['wins_a'], '/', f['sign6']['total'],
              'p', round(f['sign6']['binom_p'], 4))
    if 'H3_knn_vs_sap' in out:
        f = out['H3_knn_vs_sap']
        print('H3 knn_vs_sap rel%', round(f['rel_delta_pct'], 2),
              'W', round(f['wilcoxon_p'], 4), 'BF', round(f['bf_p'], 4),
              'HL', round(f['hl'], 4), [round(x, 4) for x in f['hl_ci95']])
    if 'supplementary_elf_vs_gp_b3' in out:
        for key in ['supplementary_elf_vs_gp_b3', 'supplementary_elf_vs_gp_b3_drift7']:
            f = out[key]
            print(key, 'rel%', round(f['rel_delta_pct'], 2),
                  'W', round(f['wilcoxon_p'], 4), 'BF', round(f['bf_p'], 4),
                  'HL', round(f['hl'], 4), [round(x, 4) for x in f['hl_ci95']],
                  'worst', round(f['worst_a'], 4), 'vs', round(f['worst_b'], 4))
    print('WROTE results_e10_stats.json')


if __name__ == '__main__':
    main()
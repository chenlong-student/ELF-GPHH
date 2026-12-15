import json

import numpy as np
from scipy import stats

FAMS = ('gdb', 'val', 'egl')
OFF = ('e9_noreeval', 'e9_nohybrid', 'e9_nosurrogate')
out = {}

for fam in FAMS:
    recs = json.load(open(f'results_e9_{fam}.json'))['results']
    by = {}
    for r in recs:
        by.setdefault(r['method'], {})[r['seed']] = r
    e6 = json.load(open(f'results_e6_{fam}.json'))['results']
    base = {r['seed']: r for r in e6 if r['method'] == 'baseline3'}
    e6elf = {r['seed']: r for r in e6 if r['method'] == 'elf_greedy4'}
    seeds = sorted(by['e9_full'])
    full = by['e9_full']
    g1 = all(full[s]['test_cells'] == e6elf[s]['test_cells']
             and full[s]['train_sims'] == e6elf[s]['train_sims']
             and full[s]['train_best_fit'] == e6elf[s]['train_best_fit']
             and full[s]['conv_last20'] == e6elf[s]['conv_last20'] for s in seeds)
    print(f'== {fam} == G1 bitwise vs E6: {"PASS" if g1 else "FAIL"} (n={len(seeds)})')
    famout = {'g1': g1, 'arms': {}}
    ps = {}
    for m in OFF:
        a = np.array([by[m][s]['drift_mean'] for s in seeds])
        b = np.array([full[s]['drift_mean'] for s in seeds])
        w = stats.wilcoxon(a, b)
        bf = stats.levene(a, b, center='median')
        rel = 100 * (a.mean() - b.mean()) / b.mean()
        ps[m] = w.pvalue
        sign = sum(1 for s in seeds for ci in range(1, 8)
                   if by[m][s]['test_cells'][ci] > full[s]['test_cells'][ci])
        famout['arms'][m] = {'drift': float(a.mean()), 'rel_pct': float(rel),
                             'wilcoxon_p': float(w.pvalue), 'bf_p': float(bf.pvalue),
                             'worst': float(a.max()),
                             'sign_worse_vs_full': sign}
        print(f'  {m:15s} drift {a.mean():.4f} rel {rel:+.2f}% W p={w.pvalue:.4g} '
              f'BF p={bf.pvalue:.4g} worst {a.max():.4f} vs {b.max():.4f} '
              f'sign {sign}/210')
    order = sorted(ps, key=ps.get)
    adj = {}
    for i, m in enumerate(order):
        adj[m] = min(1.0, ps[m] * (3 - i))
    for i in range(1, 3):
        adj[order[i]] = max(adj[order[i]], adj[order[i - 1]])
    for m in OFF:
        famout['arms'][m]['holm_p'] = float(adj[m])
        rel = famout['arms'][m]['rel_pct']
        if adj[m] < 0.05:
            verdict = 'confirmed' if rel > 0 else 'harmful-candidate'
        elif abs(rel) < 0.5:
            verdict = 'redundant'
        else:
            verdict = 'inconclusive'
        famout['arms'][m]['verdict'] = verdict
        print(f'    {m:15s} Holm p={adj[m]:.4g} -> {verdict}')
    # culprit rule vs deposited E6 baseline (pre-registered for egl)
    fb = np.array([full[s]['drift_mean'] for s in seeds])
    bb = np.array([float(np.mean(base[s]['test_cells'][1:])) for s in seeds])
    full_sign = sum(1 for s in seeds for ci in range(1, 8)
                    if full[s]['test_cells'][ci] > base[s]['test_cells'][ci])
    full_sign_p = stats.binomtest(full_sign, 210, 0.5).pvalue
    famout['full_vs_e6base'] = {'rel_pct': float(100 * (fb.mean() - bb.mean()) / bb.mean()),
                                'sign_worse': full_sign, 'sign_p': float(full_sign_p)}
    print(f'  full vs E6 baseline: rel {100*(fb.mean()-bb.mean())/bb.mean():+.2f}% '
          f'sign {full_sign}/210 p={full_sign_p:.3g}')
    for m in OFF:
        a = np.array([by[m][s]['drift_mean'] for s in seeds])
        relb = 100 * (a.mean() - bb.mean()) / bb.mean()
        sb = sum(1 for s in seeds for ci in range(1, 8)
                 if by[m][s]['test_cells'][ci] > base[s]['test_cells'][ci])
        pb = stats.binomtest(sb, 210, 0.5).pvalue
        flag = abs(relb) < 0.5 and pb > 0.05 and full_sign_p < 0.05
        famout['arms'][m]['vs_e6base'] = {'rel_pct': float(relb), 'sign_worse': sb,
                                          'sign_p': float(pb), 'culprit_flag': bool(flag)}
        print(f'    {m:15s} vs E6 base rel {relb:+.2f}% sign {sb}/210 p={pb:.3g}'
              f'{"  CULPRIT-FLAG" if flag else ""}')
    # diversity trajectories
    occ = {m: np.array([np.mean(by[m][s]['extra']['occ_hist'][1:]) for s in seeds])
           for m in ('e9_full', 'e9_nohybrid')}
    identical = bool(np.all(occ['e9_full'] == occ['e9_nohybrid']))
    w = stats.wilcoxon(occ['e9_full'], occ['e9_nohybrid']) if not identical else None
    occ_p = 1.0 if identical else float(w.pvalue)
    famout['occ'] = {'full': float(occ['e9_full'].mean()),
                     'nohybrid': float(occ['e9_nohybrid'].mean()), 'p': occ_p,
                     'identical': identical}
    print(f'  occupancy full {occ["e9_full"].mean():.3f} vs nohybrid '
          f'{occ["e9_nohybrid"].mean():.3f} p={occ_p:.4g}'
          + (' (IDENTICAL trajectories, test undefined)' if identical else ''))
    for m in ('e9_full', 'e9_nohybrid'):
        t3, streak = [], []
        for s in seeds:
            oh = by[m][s]['extra']['occ_hist'][1:]
            hit = [i + 1 for i, v in enumerate(oh) if v >= 3]
            t3.append(hit[0] if hit else len(oh) + 1)
            best = cur = 0
            for v in oh:
                cur = cur + 1 if v == 1 else 0
                best = max(best, cur)
            streak.append(best)
        print(f'    {m:15s} gens-to->=3 median {np.median(t3):.0f} '
              f'occ==1 streak median {np.median(streak):.0f} max {max(streak)}')
    # budget / wall
    for m in by:
        budget = {'gdb': 24000, 'val': 24000, 'egl': 12000}[fam]
        sf = [budget - by[m][s]['train_sims'] for s in seeds]
        wl = [by[m][s]['wall_s'] for s in seeds]
        print(f'  {m:15s} shortfall max {max(sf)} ({max(sf)/budget:.2%}) '
              f'wall mean {np.mean(wl):.1f}s')
    out[fam] = famout

# Holm across families for the diversity test
pv = {f: out[f]['occ']['p'] for f in FAMS}
order = sorted(pv, key=pv.get)
adj = {}
for i, f in enumerate(order):
    adj[f] = min(1.0, pv[f] * (3 - i))
for i in range(1, 3):
    adj[order[i]] = max(adj[order[i]], adj[order[i - 1]])
for f in FAMS:
    out[f]['occ']['holm_p'] = float(adj[f])
print('diversity Holm across families:', {f: round(adj[f], 4) for f in order})
json.dump(out, open('results_e9_stats.json', 'w'), indent=1)
print('stats deposited results_e9_stats.json')
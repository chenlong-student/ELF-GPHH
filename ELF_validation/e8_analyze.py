import json

import numpy as np
from scipy import stats

recs = json.load(open('results_e8.json'))['results']
by = {}
for r in recs:
    by.setdefault(r['method'], {})[r['seed']] = r
seeds = sorted(by['e8_full'])
full = by['e8_full']

print('G1 full vs deposited elf_greedy4:')
dep = {r['seed']: r for r in json.load(open('results_greedy4.json'))['results']
       if r['method'] == 'elf_greedy4'}
dmax = max(abs(full[s]['drift_mean'] - float(np.mean(dep[s]['test_cells'][1:]))) for s in seeds)
print('  max |drift diff| =', dmax, 'PASS' if dmax < 1e-9 else 'FAIL')

print('G4 budget/wall:')
for m in by:
    sf = [12000 - by[m][s]['train_sims'] for s in seeds]
    wl = [by[m][s]['wall_s'] for s in seeds]
    print(f'  {m:15s} shortfall max={max(sf)} ({max(sf)/12000:.2%})  wall mean={np.mean(wl):.2f}s')

print('G2 component arms vs full (paired, n=30):')
ps = {}
for m in ('e8_noreeval', 'e8_nohybrid', 'e8_nosurrogate'):
    a = np.array([by[m][s]['drift_mean'] for s in seeds])
    b = np.array([full[s]['drift_mean'] for s in seeds])
    d = a - b
    w = stats.wilcoxon(a, b)
    bf = stats.levene(a, b, center='median')
    rel = 100 * (a.mean() - b.mean()) / b.mean()
    ps[m] = w.pvalue
    sign_pos = sum(1 for s in seeds for ci in range(1, 8)
                   if by[m][s]['test_cells'][ci] > full[s]['test_cells'][ci])
    sign_p = stats.binomtest(sign_pos, 210, 0.5).pvalue
    print(f'  {m:15s} drift {a.mean():.4f} vs {b.mean():.4f}  rel={rel:+.2f}%  '
          f'Wilcoxon p={w.pvalue:.4g}  BF p={bf.pvalue:.4g}  '
          f'worst {a.max():.4f} vs {b.max():.4f}  sign {sign_pos}/210 p={sign_p:.3g}')
order = sorted(ps, key=ps.get)
adj = {}
for i, m in enumerate(order):
    adj[m] = min(1.0, ps[m] * (3 - i))
for i in range(1, 3):
    adj[order[i]] = max(adj[order[i]], adj[order[i - 1]])
print('  Holm:', {m: round(adj[m], 4) for m in order})

print('G3 diversity full vs nohybrid (per-seed mean generation-end occupancy):')
occ = {m: np.array([np.mean(by[m][s]['extra']['occ_hist'][1:]) for s in seeds])
       for m in ('e8_full', 'e8_nohybrid')}
w = stats.wilcoxon(occ['e8_full'], occ['e8_nohybrid'])
print(f'  full {occ["e8_full"].mean():.3f}+/-{occ["e8_full"].std():.3f}  '
      f'nohybrid {occ["e8_nohybrid"].mean():.3f}+/-{occ["e8_nohybrid"].std():.3f}  p={w.pvalue:.4g}')
for m in ('e8_full', 'e8_nohybrid', 'e8_noreeval', 'e8_nosurrogate'):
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
    pool = np.array([np.mean(by[m][s]['extra']['pool_hist'][1:]) for s in seeds])
    print(f'  {m:15s} gens-to->=3 cells median={np.median(t3):.0f}  '
          f'longest occ==1 streak median={np.median(streak):.0f} max={max(streak)}  '
          f'mean pool={pool.mean():.1f}')

json.dump({'g1_max_diff': dmax,
           'arms': {m: {'drift_mean': float(np.mean([by[m][s]['drift_mean'] for s in seeds])),
                        'wilcoxon_p': ps.get(m), 'holm_p': adj.get(m)} for m in by},
           'occ_full': float(occ['e8_full'].mean()), 'occ_nohybrid': float(occ['e8_nohybrid'].mean()),
           'occ_p': w.pvalue},
          open('results_e8_stats.json', 'w'), indent=1)
print('stats deposited results_e8_stats.json')
# -*- coding: utf-8 -*-
"""E10 stage-2 benchmark analysis: merges new-arm records with the deposited
E6 (baseline3 -> gp_b3) and E9 (e9_full -> elf_core) references, deduplicates
smoke/main double-writes (asserting bit-identity), and recomputes every
number per family. Primary drift6, sensitivity drift7, H1 Holm family of
three paired Wilcoxon tests, BF secondary, HL CIs, per-(seed,cell) signs.
"""
import json

import numpy as np

from e10_analyze import holm, paired, sign_counts

FAMILIES = ['gdb', 'val', 'egl']
NEW = ['e10_sap', 'e10_sap_ow', 'e10_knn', 'e10_ms']
PRIMARY = ['e10_sap', 'e10_sap_ow', 'e10_ms']
REF = 'elf_core'
SEEDS = list(range(42, 72))


def endpoints(r):
    tc = r['test_cells']
    r['drift6'] = float(np.mean(tc[1:7]))
    r['drift7'] = float(np.mean(tc[1:]))
    return r


def load_family(fam):
    by, dups, shas = {}, [], set()
    for line in open(f'results_e10_bench_{fam}.jsonl'):
        r = json.loads(line)
        shas.add(r['code_sha'])
        slot = by.setdefault(r['method'], {})
        if r['seed'] in slot:
            old = slot[r['seed']]
            same = (old['test_cells'] == r['test_cells']
                    and old['train_sims'] == r['train_sims']
                    and old['conv_last20'] == r['conv_last20'])
            dups.append({'method': r['method'], 'seed': r['seed'],
                         'bit_identical': bool(same)})
            assert same, (fam, r['method'], r['seed'])
            continue
        slot[r['seed']] = endpoints(r)
    e6 = json.load(open(f'results_e6_{fam}.json'))
    rows = e6['results'] if isinstance(e6, dict) else e6
    by['gp_b3'] = {r['seed']: endpoints(dict(r)) for r in rows
                   if r['method'] == 'baseline3'}
    by[REF] = {r['seed']: endpoints(dict(r)) for r in
               (json.loads(l) for l in open(f'results_e9_{fam}.jsonl'))
               if r['method'] == 'e9_full'}
    missing = {m: sorted(set(SEEDS) - set(by.get(m, {}))) for m in [REF, 'gp_b3'] + NEW}
    return by, dups, sorted(shas), {m: v for m, v in missing.items() if v}


def main():
    out = {'endpoint_primary': 'drift6', 'endpoint_sensitivity': 'drift7',
           'families': {}}
    for fam in FAMILIES:
        by, dups, shas, missing = load_family(fam)
        f_out = {'duplicate_records': dups, 'code_shas': shas,
                 'missing_seeds': missing}
        if missing:
            out['families'][fam] = f_out
            print(fam, 'INCOMPLETE', missing)
            continue
        tests = [paired(by, REF, arm, 'drift6') for arm in PRIMARY]
        adj = holm([t['wilcoxon_p'] for t in tests])
        f_out['H1_family'] = {}
        for arm, t, p in zip(PRIMARY, tests, adj):
            t['holm_p'] = p
            t['sign6'] = sign_counts(by, REF, arm, list(range(1, 7)))
            t['sign7_sens'] = sign_counts(by, REF, arm, list(range(1, 8)))
            f_out['H1_family'][f'{REF}_vs_{arm}'] = t
        f_out['H1_sensitivity_drift7'] = {
            f'{REF}_vs_{arm}': paired(by, REF, arm, 'drift7') for arm in PRIMARY}
        f_out['H3_knn_vs_sap'] = paired(by, 'e10_knn', 'e10_sap', 'drift6')
        f_out['supplementary_elf_vs_gp_b3'] = paired(by, REF, 'gp_b3', 'drift6')
        f_out['supplementary_elf_vs_gp_b3_drift7'] = paired(by, REF, 'gp_b3', 'drift7')
        f_out['descriptives'] = {
            m: {'n': len(by[m]),
                'drift6_mean': float(np.mean([r['drift6'] for r in by[m].values()])),
                'drift6_std': float(np.std([r['drift6'] for r in by[m].values()], ddof=1)),
                'drift6_worst': float(max(r['drift6'] for r in by[m].values())),
                'drift7_mean': float(np.mean([r['drift7'] for r in by[m].values()]))}
            for m in ['gp_b3'] + NEW + [REF]}
        out['families'][fam] = f_out
        print('==', fam, 'shas', shas, 'dups', len(dups))
        for k, t in f_out['H1_family'].items():
            print('  ', k, 'rel%', round(t['rel_delta_pct'], 2),
                  'W', round(t['wilcoxon_p'], 4), 'Holm', round(t['holm_p'], 4),
                  'BF', round(t['bf_p'], 4), 'HL', round(t['hl'], 4),
                  [round(x, 4) for x in t['hl_ci95']],
                  'sign6', t['sign6']['wins_a'], '/', t['sign6']['total'],
                  'p', round(t['sign6']['binom_p'], 4))
        t = f_out['H3_knn_vs_sap']
        print('   knn_vs_sap rel%', round(t['rel_delta_pct'], 2),
              'W', round(t['wilcoxon_p'], 4), 'BF', round(t['bf_p'], 4))
        t = f_out['supplementary_elf_vs_gp_b3']
        print('   elf_vs_gp_b3 rel%', round(t['rel_delta_pct'], 2),
              'W', round(t['wilcoxon_p'], 4),
              'worst', round(t['worst_a'], 4), 'vs', round(t['worst_b'], 4))
    json.dump(out, open('results_e10_bench_stats.json', 'w'), indent=1)
    print('WROTE results_e10_bench_stats.json')


if __name__ == '__main__':
    main()
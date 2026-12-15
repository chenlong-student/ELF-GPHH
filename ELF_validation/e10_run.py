# -*- coding: utf-8 -*-
"""E10 orchestration (design v3). Probe scale: 12k budget, seeds 42-101,
6 arms (2 references re-run in-environment + 4 new). jsonl resume with
bad-tail tolerance, atomic summary, per-record code hash + config.
Usage: python3.11 e10_run.py {manifest|smoke|knn_pilot|main} [arm]
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import sklearn

import elf_experiment as ef
import e10_methods as em

BUDGET = 12000
SEEDS_MAIN = list(range(42, 102))
SEEDS_PILOT = [42, 43, 44]
JSONL = 'results_e10_probe.jsonl'
ARMS = ['gp_b3', 'elf_core', 'e10_sap', 'e10_sap_ow', 'e10_knn', 'e10_ms']


def code_sha():
    h = hashlib.sha256()
    for fn in ['elf_experiment.py', 'e10_methods.py', 'e10_run.py']:
        h.update(open(fn, 'rb').read())
    return h.hexdigest()[:16]


def pools():
    p4 = [ef.Instance(12, 0.5, 0.2, 0.4, seed=100 + i) for i in range(4)]
    p8 = p4 + [ef.Instance(24, 0.5, 0.45, 0.25, seed=200 + i) for i in range(4)]
    return p4, p8


def run_arm(arm, sd, knn_k=None):
    p4, p8 = pools()
    rng = np.random.default_rng(sd)
    evalf = ef.Eval(p4, rng, batch=3)
    cfg = {'budget': BUDGET, 'batch': 3}
    if arm == 'gp_b3':
        r = ef.run_baseline(p4, rng, BUDGET, evalf)
    elif arm == 'elf_core':
        r = ef.run_elf(p4, rng, BUDGET, evalf, beta=0.0, grid=4,
                       reeval=True, hybrid=True)
        cfg.update(beta=0.0, grid=4, reeval=True, hybrid=True)
    elif arm == 'e10_sap':
        r = em.run_sap(p4, rng, BUDGET, evalf, overwrite=False, kind='rf')
        cfg.update(overwrite=False, kind='rf')
    elif arm == 'e10_sap_ow':
        r = em.run_sap(p4, rng, BUDGET, evalf, overwrite=True, kind='rf')
        cfg.update(overwrite=True, kind='rf')
    elif arm == 'e10_knn':
        assert knn_k is not None, 'k must be fixed by knn_pilot before main'
        r = em.run_sap(p4, rng, BUDGET, evalf, overwrite=False,
                       kind='knn', knn_k=knn_k)
        cfg.update(overwrite=False, kind='knn', knn_k=knn_k)
    elif arm == 'e10_ms':
        evalf = ef.Eval(p8, rng, batch=3)
        r = ef.run_baseline(p8, rng, BUDGET, evalf)
        cfg.update(pool='8inst_coverage')
    else:
        raise ValueError(arm)
    tc = ef.evaluate_test(r['best'], r.get('weights'))
    return {'method': arm, 'seed': sd, 'train_sims': evalf.sims,
            'train_best_fit': r['best_fit'],
            'test_cells': tc,
            'drift6': float(np.mean(tc[1:7])),
            'drift7': float(np.mean(tc[1:])),
            'extra': r['extra'], 'hist': r['hist'],
            'code_sha': code_sha(), 'arm_config': cfg,
            'versions': {'sklearn': sklearn.__version__,
                         'numpy': np.__version__}}


def load_done():
    done, good = set(), []
    try:
        with open(JSONL) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    break  # bad tail from interrupted write: truncate
                done.add((r['method'], r['seed']))
                good.append(line)
    except FileNotFoundError:
        pass
    with open(JSONL, 'w') as fh:
        fh.writelines(good)
    return done


def append(rec):
    with open(JSONL, 'a') as fh:
        fh.write(json.dumps(rec) + '\n')
    print(rec['method'], 'seed', rec['seed'], 'sims', rec['train_sims'],
          'drift6', round(rec['drift6'], 4), 'drift7', round(rec['drift7'], 4),
          flush=True)


def summarize():
    recs = [json.loads(l) for l in open(JSONL)]
    tmp = 'results_e10_probe.json.tmp'
    json.dump({'budget': BUDGET, 'seeds': SEEDS_MAIN,
               'test_matrix': ef.test_matrix(), 'results': recs},
              open(tmp, 'w'), indent=1)
    os.replace(tmp, 'results_e10_probe.json')
    print('WROTE results_e10_probe.json records', len(recs), flush=True)


def manifest():
    m = {'code_sha256': {fn: hashlib.sha256(open(fn, 'rb').read()).hexdigest()
                         for fn in ['elf_experiment.py', 'e10_methods.py',
                                    'e10_run.py', 'pilot_bench.py']},
         'versions': {'sklearn': sklearn.__version__, 'numpy': np.__version__},
         'design': 'E10_design.md v3'}
    json.dump(m, open('e10_manifest.json', 'w'), indent=1)
    print(json.dumps(m, indent=1))


def smoke():
    """Stage 0: 3 seeds x all arms + reference bit-exact check vs old data."""
    old = {}
    for fn, m in [('results_round4.json', 'baseline3'),
                  ('results_greedy4.json', 'elf_greedy4')]:
        d = json.load(open(fn))
        for r in d['results']:
            if r['method'] == m:
                old[(m, r['seed'])] = r['test_cells']
    ref_map = {'gp_b3': 'baseline3', 'elf_core': 'elf_greedy4'}
    knn_k = json.load(open('e10_knn_k.json'))['k'] if os.path.exists('e10_knn_k.json') else 5
    ok = True
    for arm in ARMS:
        for sd in SEEDS_PILOT:
            t0 = time.time()
            rec = run_arm(arm, sd, knn_k=knn_k)
            wall = time.time() - t0
            util_ok = rec['train_sims'] <= BUDGET
            if arm in ref_map:
                bit = old.get((ref_map[arm], sd))
                exact = bit is not None and rec['test_cells'] == bit
                print('BITCHECK', arm, sd, 'EXACT' if exact else 'MISMATCH', flush=True)
                ok = ok and exact
            if not util_ok or wall > 60:
                ok = False
            print('SMOKE', arm, sd, 'sims', rec['train_sims'],
                  'wall', round(wall, 1), 'drift6', round(rec['drift6'], 4),
                  flush=True)
    print('SMOKE VERDICT:', 'PASS' if ok else 'FAIL', flush=True)


def knn_pilot():
    """Pre-registered k selection: 3 seeds x k in {5,15,31}, min mean drift6,
    tie -> smaller k. Fixed BEFORE main runs."""
    scores = {}
    for k in (5, 15, 31):
        vals = []
        for sd in SEEDS_PILOT:
            p4, _ = pools()
            rng = np.random.default_rng(sd)
            evalf = ef.Eval(p4, rng, batch=3)
            r = em.run_sap(p4, rng, BUDGET, evalf, kind='knn', knn_k=k)
            tc = ef.evaluate_test(r['best'])
            vals.append(float(np.mean(tc[1:7])))
            print('KNN_PILOT k', k, 'seed', sd, 'drift6', round(vals[-1], 4), flush=True)
        scores[k] = float(np.mean(vals))
    best_k = min(scores, key=lambda k: (scores[k], k))
    json.dump({'k': best_k, 'scores': scores, 'rule': 'min mean drift6 over seeds 42-44, tie smaller k'},
              open('e10_knn_k.json', 'w'), indent=1)
    print('KNN_PILOT SELECTED k =', best_k, scores, flush=True)


def main():
    mode = sys.argv[1]
    if mode == 'manifest':
        manifest()
        return
    if mode == 'smoke':
        smoke()
        return
    if mode == 'knn_pilot':
        knn_pilot()
        return
    if mode == 'main':
        knn_k = json.load(open('e10_knn_k.json'))['k']
        done = load_done()
        arms = [sys.argv[2]] if len(sys.argv) > 2 else ARMS
        for arm in arms:
            for sd in SEEDS_MAIN:
                if (arm, sd) in done:
                    continue
                t0 = time.time()
                rec = run_arm(arm, sd, knn_k=knn_k)
                rec['wall_s'] = round(time.time() - t0, 2)
                append(rec)
        summarize()
        return
    raise ValueError(mode)


if __name__ == '__main__':
    main()
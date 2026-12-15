# -*- coding: utf-8 -*-
"""E10 stage-2 benchmark runner (design v3 appendix §10).
Families gdb/val 24k, egl 12k; seeds 42-71; 4 new arms; references reused
from E6 (baseline3) / E9 (e9_full), bit-verified there.
Usage: python3.11 e10_bench_run.py {smoke|main} <family> [arm]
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
from bench_loader import BenchInstance, set_files
from pilot_bench import build, convergence, test_cells

BUDGETS = {'gdb': 24000, 'val': 24000, 'egl': 12000}
SEEDS = list(range(42, 72))
SEEDS_SMOKE = [42, 43, 44]
ARMS = ['e10_sap', 'e10_sap_ow', 'e10_knn', 'e10_ms']
KNN_K = json.load(open(os.path.join(os.path.dirname(__file__), 'e10_knn_k.json')))['k']


def code_sha():
    h = hashlib.sha256()
    for fn in ['elf_experiment.py', 'e10_methods.py', 'e10_bench_run.py',
               'pilot_bench.py', 'bench_loader.py']:
        h.update(open(os.path.join(os.path.dirname(__file__), fn), 'rb').read())
    return h.hexdigest()[:16]


def ms_pool(setname):
    files = set_files(setname)
    cand = files[6:-2]
    idx = [0, len(cand) // 3, 2 * len(cand) // 3, len(cand) - 1]
    train, _, _ = build(setname)
    return train + [BenchInstance(cand[i], 0.45, 0.25) for i in idx]


def run_arm(arm, setname, sd):
    budget = BUDGETS[setname]
    trainpool, matrix, cellpools = build(setname)
    pool = ms_pool(setname) if arm == 'e10_ms' else trainpool
    rng = np.random.default_rng(sd)
    evalf = ef.Eval(pool, rng, batch=3)
    cfg = {'budget': budget, 'batch': 3, 'family': setname}
    if arm == 'e10_sap':
        r = em.run_sap(pool, rng, budget, evalf, overwrite=False, kind='rf')
        cfg.update(overwrite=False, kind='rf')
    elif arm == 'e10_sap_ow':
        r = em.run_sap(pool, rng, budget, evalf, overwrite=True, kind='rf')
        cfg.update(overwrite=True, kind='rf')
    elif arm == 'e10_knn':
        r = em.run_sap(pool, rng, budget, evalf, kind='knn', knn_k=KNN_K)
        cfg.update(kind='knn', knn_k=KNN_K)
    elif arm == 'e10_ms':
        r = ef.run_baseline(pool, rng, budget, evalf)
        cfg.update(pool='8inst_coverage', ms_instances=[i.name for i in pool[4:]])
    else:
        raise ValueError(arm)
    tc = test_cells(r['best'], cellpools)
    return {'method': arm, 'seed': sd, 'train_sims': evalf.sims,
            'train_best_fit': r['best_fit'], 'test_cells': tc,
            'drift6': float(np.mean(tc[1:7])), 'drift7': float(np.mean(tc[1:])),
            'conv_last20': convergence(r['hist']),
            'extra': r['extra'], 'hist': r['hist'],
            'code_sha': code_sha(), 'arm_config': cfg,
            'versions': {'sklearn': sklearn.__version__, 'numpy': np.__version__}}


def paths(setname):
    return f'results_e10_bench_{setname}.jsonl', f'results_e10_bench_{setname}.json'


def load_done(jsonl):
    done, good = set(), []
    try:
        for line in open(jsonl):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                break
            done.add((r['method'], r['seed']))
            good.append(line)
    except FileNotFoundError:
        pass
    with open(jsonl, 'w') as fh:
        fh.writelines(good)
    return done


def summarize(setname):
    jsonl, out = paths(setname)
    recs = [json.loads(l) for l in open(jsonl)]
    tmp = out + '.tmp'
    json.dump({'set': setname, 'budget': BUDGETS[setname], 'seeds': SEEDS,
               'results': recs}, open(tmp, 'w'), indent=1)
    os.replace(tmp, out)
    print('WROTE', out, 'records', len(recs), flush=True)


def main():
    mode, setname = sys.argv[1], sys.argv[2]
    jsonl, _ = paths(setname)
    done = load_done(jsonl)
    if mode == 'smoke':
        arms, seeds = ARMS, SEEDS_SMOKE
    elif mode == 'main':
        arms = [sys.argv[3]] if len(sys.argv) > 3 else ARMS
        seeds = SEEDS
    else:
        raise ValueError(mode)
    for arm in arms:
        for sd in seeds:
            if (arm, sd) in done:
                continue
            t0 = time.time()
            rec = run_arm(arm, setname, sd)
            rec['wall_s'] = round(time.time() - t0, 2)
            with open(jsonl, 'a') as fh:
                fh.write(json.dumps(rec) + '\n')
            cap = BUDGETS[setname]
            flag = 'OK' if rec['train_sims'] <= cap else 'OVERBUDGET'
            print(setname, arm, sd, 'sims', rec['train_sims'], flag,
                  'drift6', round(rec['drift6'], 4), 'wall', rec['wall_s'], flush=True)
    summarize(setname)
    print('CHUNK', setname, mode, 'DONE', flush=True)


if __name__ == '__main__':
    main()
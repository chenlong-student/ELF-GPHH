import json
import time

import numpy as np

import elf_experiment as ef
from bench_loader import BenchInstance, set_files

SETS = ['gdb', 'val', 'egl']
SEEDS = [42, 43, 44]
BUDGET = 12000
METHODS = ['elf_greedy4', 'baseline3']


def build(setname):
    files = set_files(setname)
    train, small, large = files[0:4], files[4:6], files[-2:]
    trainpool = [BenchInstance(p, 0.2, 0.4) for p in train]
    matrix, cellpools = [], []
    for lv, insts in [('s', small), ('l', large)]:
        for cv in (0.2, 0.45):
            for tight in (0.4, 0.25):
                matrix.append([lv, cv, tight])
                cellpools.append([BenchInstance(p, cv, tight) for p in insts])
    return trainpool, matrix, cellpools


def saturation(trainpool):
    rng = np.random.default_rng(7)
    fr = []
    for _ in range(30):
        t = ef.rand_tree(rng, 0)
        probe = ef.features(t)[-6:]
        fr.append(float(np.mean(np.abs(probe) >= 9.999)))
    return float(np.mean(fr))


def test_cells(best, cellpools):
    out = []
    for ci, pool in enumerate(cellpools):
        vals = []
        for j, inst in enumerate(pool):
            for r in range(3):
                rng = np.random.default_rng(5000 + ci * 100 + j * 10 + r)
                c, f, _, _ = ef.simulate(inst, best, rng)
                vals.append(c / inst.LB)
        out.append(float(np.mean(vals)))
    return out


def convergence(hist):
    sims = [h[0] for h in hist]
    fit = [h[1] for h in hist]
    cut = 0.8 * sims[-1]
    at80 = min(f for s, f in zip(sims, fit) if s <= cut)
    return float((at80 - fit[-1]) / fit[-1])


def main():
    for setname in SETS:
        trainpool, matrix, cellpools = build(setname)
        sat = saturation(trainpool)
        results = []
        for m in METHODS:
            for sd in SEEDS:
                t0 = time.time()
                rng = np.random.default_rng(sd)
                evalf = ef.Eval(trainpool, rng, batch=3)
                if m == 'elf_greedy4':
                    r = ef.run_elf(trainpool, rng, BUDGET, evalf,
                                   beta=0.0, grid=4, reeval=True, hybrid=True)
                else:
                    r = ef.run_baseline(trainpool, rng, BUDGET, evalf)
                tc = test_cells(r['best'], cellpools)
                results.append({'method': m, 'seed': sd,
                                'train_sims': evalf.sims,
                                'train_best_fit': r['best_fit'],
                                'wall_s': time.time() - t0,
                                'test_cells': tc,
                                'conv_last20': convergence(r['hist'])})
                print(setname, m, sd, 'sims', evalf.sims,
                      'drift', round(float(np.mean(tc[1:])), 4),
                      'conv', round(results[-1]['conv_last20'], 4),
                      'wall', round(results[-1]['wall_s'], 1), flush=True)
        out = {'set': setname, 'budget': BUDGET, 'seeds': SEEDS,
               'test_matrix': matrix, 'probe_saturation': sat,
               'train_instances': [i.name for i in trainpool],
               'results': results}
        path = f'results_pilot_{setname}.json'
        json.dump(out, open(path, 'w'), indent=1)
        print('WROTE', path, 'saturation', round(sat, 3), flush=True)


if __name__ == '__main__':
    main()
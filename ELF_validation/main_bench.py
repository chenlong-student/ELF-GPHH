import json
import sys
import time

import numpy as np

import elf_experiment as ef
from pilot_bench import build, convergence, test_cells

BUDGETS = {'gdb': 24000, 'val': 24000, 'egl': 12000}
SEEDS = list(range(42, 72))
METHODS = ['elf_greedy4', 'baseline3']


def main(setname, only_method=None):
    budget = BUDGETS[setname]
    trainpool, matrix, cellpools = build(setname)
    jsonl = f'results_e6_{setname}.jsonl'
    done = set()
    try:
        for line in open(jsonl):
            r = json.loads(line)
            done.add((r['method'], r['seed']))
    except FileNotFoundError:
        pass
    results = []
    for m in METHODS:
        if only_method and m != only_method:
            continue
        for sd in SEEDS:
            if (m, sd) in done:
                continue
            t0 = time.time()
            rng = np.random.default_rng(sd)
            evalf = ef.Eval(trainpool, rng, batch=3)
            if m == 'elf_greedy4':
                r = ef.run_elf(trainpool, rng, budget, evalf,
                               beta=0.0, grid=4, reeval=True, hybrid=True)
            else:
                r = ef.run_baseline(trainpool, rng, budget, evalf)
            tc = test_cells(r['best'], cellpools)
            rec = {'method': m, 'seed': sd,
                   'train_sims': evalf.sims,
                   'train_best_fit': r['best_fit'],
                   'wall_s': time.time() - t0,
                   'test_cells': tc,
                   'conv_last20': convergence(r['hist'])}
            with open(jsonl, 'a') as fh:
                fh.write(json.dumps(rec) + '\n')
            results.append(rec)
            print(setname, m, sd, 'sims', evalf.sims,
                  'drift', round(float(np.mean(tc[1:])), 4),
                  'wall', round(rec['wall_s'], 1), flush=True)
    allrec = [json.loads(line) for line in open(jsonl)]
    out = {'set': setname, 'budget': budget, 'seeds': SEEDS,
           'test_matrix': matrix,
           'train_instances': [i.name for i in trainpool],
           'results': allrec}
    path = f'results_e6_{setname}.json'
    json.dump(out, open(path, 'w'), indent=1)
    print('WROTE', path, 'records', len(allrec), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
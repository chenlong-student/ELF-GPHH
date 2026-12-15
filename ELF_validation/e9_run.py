import json
import sys
import time

import numpy as np

import elf_experiment as ef
from pilot_bench import build, convergence, test_cells

BUDGETS = {'gdb': 24000, 'val': 24000, 'egl': 12000}
SEEDS = list(range(42, 72))
ARMS = {
    'e9_full':        dict(beta=0.0, grid=4, reeval=True,  hybrid=True,  surrogate=True),
    'e9_noreeval':    dict(beta=0.0, grid=4, reeval=False, hybrid=True,  surrogate=True),
    'e9_nohybrid':    dict(beta=0.0, grid=4, reeval=True,  hybrid=False, surrogate=True),
    'e9_nosurrogate': dict(beta=0.0, grid=4, reeval=True,  hybrid=True,  surrogate=False),
}


def main(setname, arm):
    budget = BUDGETS[setname]
    trainpool, matrix, cellpools = build(setname)
    jsonl = f'results_e9_{setname}.jsonl'
    done = set()
    try:
        for line in open(jsonl):
            r = json.loads(line)
            done.add((r['method'], r['seed']))
    except FileNotFoundError:
        pass
    for sd in SEEDS:
        if (arm, sd) in done:
            continue
        t0 = time.time()
        rng = np.random.default_rng(sd)
        evalf = ef.Eval(trainpool, rng, batch=3)
        r = ef.run_elf(trainpool, rng, budget, evalf, **ARMS[arm])
        tc = test_cells(r['best'], cellpools)
        rec = {'method': arm, 'seed': sd,
               'train_sims': evalf.sims,
               'train_best_fit': r['best_fit'],
               'wall_s': round(time.time() - t0, 2),
               'test_cells': tc,
               'drift_mean': float(np.mean(tc[1:])),
               'conv_last20': convergence(r['hist']),
               'extra': r['extra'], 'hist': r['hist']}
        with open(jsonl, 'a') as fh:
            fh.write(json.dumps(rec) + '\n')
        print(setname, arm, sd, 'sims', evalf.sims,
              'drift', round(rec['drift_mean'], 4),
              'occ', r['extra']['occupied_cells'],
              'wall', rec['wall_s'], flush=True)
    allrec = [json.loads(line) for line in open(jsonl)]
    out = {'set': setname, 'budget': budget, 'seeds': SEEDS,
           'test_matrix': matrix,
           'train_instances': [i.name for i in trainpool],
           'results': allrec}
    path = f'results_e9_{setname}.json'
    json.dump(out, open(path, 'w'), indent=1)
    print('WROTE', path, 'records', len(allrec), 'chunk', setname, arm, 'DONE', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
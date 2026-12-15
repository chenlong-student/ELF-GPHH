import json
import time

import numpy as np

import elf_experiment as E

BUDGET = 12000
SEEDS = list(range(42, 72))
ARMS = {
    'e8_full':        dict(beta=0.0, grid=4, reeval=True,  hybrid=True,  surrogate=True),
    'e8_noreeval':    dict(beta=0.0, grid=4, reeval=False, hybrid=True,  surrogate=True),
    'e8_nohybrid':    dict(beta=0.0, grid=4, reeval=True,  hybrid=False, surrogate=True),
    'e8_nosurrogate': dict(beta=0.0, grid=4, reeval=True,  hybrid=True,  surrogate=False),
}


def main():
    pool = [E.Instance(12, 0.5, 0.2, 0.4, seed=100 + i) for i in range(4)]
    open('results_e8.jsonl', 'w').close()
    results = []
    for m, kw in ARMS.items():
        for sd in SEEDS:
            t0 = time.time()
            rng = np.random.default_rng(sd)
            evalf = E.Eval(pool, rng, batch=3)
            r = E.run_elf(pool, rng, BUDGET, evalf, **kw)
            wall = time.time() - t0
            tv = E.evaluate_test(r['best'])
            rec = {'method': m, 'seed': sd, 'train_sims': evalf.sims,
                   'train_best_fit': r['best_fit'], 'wall_s': round(wall, 2),
                   'test_cells': tv, 'test_mean': float(np.mean(tv)),
                   'test_worst': float(np.max(tv)),
                   'drift_mean': float(np.mean(tv[1:])),
                   'extra': r['extra'], 'hist': r['hist']}
            results.append(rec)
            with open('results_e8.jsonl', 'a') as f:
                f.write(json.dumps(rec) + '\n')
            print(f"{m:15s} seed={sd} sims={evalf.sims} drift={rec['drift_mean']:.4f} "
                  f"occ={r['extra']['occupied_cells']} wall={wall:.1f}s", flush=True)
    json.dump({'budget': BUDGET, 'test_matrix': E.test_matrix(), 'results': results},
              open('results_e8.json', 'w'), indent=1)
    print('DONE', len(results), flush=True)


if __name__ == '__main__':
    main()
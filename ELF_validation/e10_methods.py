# -*- coding: utf-8 -*-
"""E10 external mechanism-control arms (design v3, 2026-12-15).
Mechanism-level internal controls, NOT reproductions of any published code.
Reuses elf_experiment (simulator / Eval / operators) without modifying it.
"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from scipy.stats import spearmanr

import elf_experiment as ef


def _prescreen_model(kind, data_X, data_y, knn_k):
    X = np.asarray(data_X)
    if kind == 'rf':
        m = RandomForestRegressor(n_estimators=12, min_samples_leaf=2,
                                  random_state=0, n_jobs=1)
        m.fit(X, np.asarray(data_y))
        return m, None, None
    mu_x, sd_x = X.mean(0), X.std(0)
    sd_x[sd_x < 1e-12] = 1.0
    m = KNeighborsRegressor(n_neighbors=knn_k, weights='distance')
    m.fit((X - mu_x) / sd_x, np.asarray(data_y))
    return m, mu_x, sd_x


def _predict(m, kind, X, mu_x, sd_x):
    X = np.asarray(X)
    if kind == 'knn':
        X = (X - mu_x) / sd_x
    return m.predict(X)


def run_sap(pool, rng, budget, evalf, overwrite=False, kind='rf', knn_k=5):
    """Operator-matched surrogate-prescreening GP (Hildebrandt&Branke/Jin
    paradigm, our surrogate configuration). Generational, P=30, tournament
    unused (prescreen replaces selection), elitism 1, hall-of-fame return.
    No QD archive / hybrid pool / elite re-evaluation. D append-only unless
    overwrite=True (arm A2)."""
    P, lam = 30, 120
    pop = [ef.rand_tree(rng, 0) for _ in range(P)]
    fit = [evalf(t)[0] for t in pop]
    hof = (min(fit), pop[int(np.argmin(fit))])
    data_X, data_y, data_h = [], [], {}
    for t, f in zip(pop, fit):
        data_X.append(ef.features(t)); data_y.append(f)
        data_h[ef.thash(t)] = len(data_y) - 1
    model, mu_x, sd_x = None, None, None
    hist = [(evalf.sims, hof[0])]
    rho_hist = []
    gen = 0
    while True:
        parents = [pop[int(rng.integers(P))] for _ in range(lam)]
        offs, seen = [], set()
        for i in range(lam):
            r = rng.random()
            if r < 0.4:
                p2 = pop[int(rng.integers(P))]
                c = ef.crossover(parents[i], p2, rng)
            else:
                c = ef.mutate(parents[i], rng)
            h = ef.thash(c)
            if h in seen:
                continue
            seen.add(h); offs.append(c)
        k = min(P, len(offs))
        if evalf.sims + evalf.batch * k > budget:
            break
        gen += 1
        if len(data_y) >= 40 and (model is None or gen % 5 == 0):
            model, mu_x, sd_x = _prescreen_model(kind, data_X, data_y, knn_k)
        if model is not None:
            preds = _predict(model, kind, [ef.features(t) for t in offs], mu_x, sd_x)
            sel = np.argsort(preds)[:k]
        else:
            sel = rng.choice(len(offs), size=k, replace=False)
            preds = None
        children, cf = [], []
        for si in sel:
            t = offs[int(si)]
            f = evalf(t)[0]
            children.append(t); cf.append(f)
            if f < hof[0]:
                hof = (f, t)
            h = ef.thash(t)
            if overwrite and h in data_h:
                data_y[data_h[h]] = f
            elif h not in data_h:
                data_X.append(ef.features(t)); data_y.append(f)
                data_h[h] = len(data_y) - 1
        if preds is not None and k >= 3:
            rho = spearmanr(preds[sel], cf).statistic
            rho_hist.append(float(rho) if np.isfinite(rho) else None)
        ob = int(np.argmin(fit))
        if fit[ob] < min(cf):
            children[0], cf[0] = pop[ob], fit[ob]
        pop, fit = children, cf
        hist.append((evalf.sims, hof[0]))
    return {'best': hof[1], 'best_fit': hof[0], 'hist': hist,
            'extra': {'gens': gen, 'hof': True, 'overwrite': overwrite,
                      'surrogate_kind': kind, 'knn_k': knn_k if kind == 'knn' else None,
                      'prescreen_rho_hist': rho_hist}}


def run_ms(pool, rng, budget, evalf):
    """Multi-scenario coverage baseline: GP-B3 skeleton (identical operators
    and hyperparameters to ef.run_baseline defaults) on an expanded pool.
    Pool expansion is handled by the caller."""
    return ef.run_baseline(pool, rng, budget, evalf)
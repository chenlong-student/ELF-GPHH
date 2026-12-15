# -*- coding: utf-8 -*-
"""
ELF (Evolution-Learning Flywheel) small-scale validation on synthetic UCARP.
Methods compared under IDENTICAL true-simulation budgets:
  baseline   : standard generational GPHH (tournament)
  baldwin    : V1, per-individual learnable terminal weights (within-lifetime hill-climb)
  elf_greedy : QD archive + surrogate prescreen, beta=0 (ablation: no uncertainty bonus)
  elf_min    : V2, QD archive + uncertainty-aware surrogate prescreen (beta=1)
  elf_full   : V3, elf_min + cell-conditioned semantic proposal injection
  handcrafted: CFH+CTD priority rule (zero training budget anchor)
Test: 3-axis drift protocol (size x demand-CV x capacity-tightness), 8 cells.
"""
import json, math, time, sys
import numpy as np
from sklearn.ensemble import RandomForestRegressor

TERMS = ['SC', 'CFH', 'CTD', 'DEM', 'RQ', 'FULL', 'FRT']
FUNCS = ['+', '-', '*', 'pdiv', 'max', 'min']
NT, NF = len(TERMS), len(FUNCS)
MAX_DEPTH, MAX_SIZE = 8, 60

PROBE_STATES = [
    (1, 1, 1, 3, 5, 0.5, 0.5), (2, 5, 3, 2, 2, 0.2, 0.8),
    (0.5, 2, 8, 4, 8, 0.8, 0.3), (3, 8, 1, 1, 1, 0.1, 0.9),
    (1, 3, 3, 3, 4, 0.4, 0.5), (2, 1, 6, 5, 6, 0.6, 0.2),
]

# ---------------- instance ----------------
class Instance:
    def __init__(self, n, req_frac, cv, tight, seed):
        rng = np.random.default_rng(seed)
        self.n, self.cv = n, cv
        pts = rng.random((n, 2))
        # MST (Prim) on complete Euclidean graph
        D = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
        intree = np.zeros(n, bool); intree[0] = True
        best = D[0].copy(); edges = set()
        for _ in range(n - 1):
            best_masked = np.where(intree, np.inf, best)
            j = int(np.argmin(best_masked))
            i = int(np.argmin(np.where(intree, D[:, j], np.inf)))
            intree[j] = True; edges.add((min(i, j), max(i, j)))
            best = np.minimum(best, D[j])
        # extra edges: 2 nearest neighbours per node
        for i in range(n):
            order = np.argsort(D[i])
            for j in order[1:4]:
                edges.add((min(i, int(j)), max(i, int(j))))
        self.edges = [(u, v, float(D[u, v])) for (u, v) in sorted(edges)]
        m = len(self.edges)
        nreq = max(4, int(req_frac * m))
        self.req = sorted(rng.choice(m, size=nreq, replace=False).tolist())
        self.dem_mean = rng.uniform(1.0, 5.0, size=nreq)
        self.Q = float(tight * self.dem_mean.sum())
        # Floyd-Warshall
        dist = np.full((n, n), np.inf); np.fill_diagonal(dist, 0.0)
        for u, v, w in self.edges:
            dist[u, v] = dist[v, u] = w
        for k in range(n):
            dist = np.minimum(dist, dist[:, k:k+1] + dist[k:k+1, :])
        self.dist = dist
        self.LB = float(sum(self.edges[i][2] for i in self.req)
                        + sum(min(dist[self.edges[i][0], 0], dist[self.edges[i][1], 0]) for i in self.req))
        self.nreq = nreq

    def sample_demands(self, rng):
        d = self.dem_mean * np.maximum(0.1, 1.0 + self.cv * rng.standard_normal(self.nreq))
        return np.minimum(d, 0.95 * self.Q)  # guard: demand never exceeds capacity

# ---------------- GP ----------------
def rand_tree(rng, depth, maxd=4):
    if depth >= maxd or rng.random() < 0.3:
        if rng.random() < 0.8:
            return ('t', int(rng.integers(NT)))
        return ('c', float(rng.choice([0.5, 1.0, 2.0])))
    return (FUNCS[int(rng.integers(NF))], rand_tree(rng, depth + 1, maxd), rand_tree(rng, depth + 1, maxd))

def eval_tree(tr, s, w=None):
    if tr[0] == 't':
        v = s[tr[1]]
        return v * w[tr[1]] if w is not None else v
    if tr[0] == 'c':
        return tr[1]
    a = eval_tree(tr[1], s, w); b = eval_tree(tr[2], s, w)
    op = tr[0]
    if op == '+': return a + b
    if op == '-': return a - b
    if op == '*': return a * b
    if op == 'pdiv': return a / b if abs(b) > 1e-6 else 1.0
    if op == 'max': return a if a > b else b
    return a if a < b else b

def nodes(tr, out=None):
    if out is None: out = []
    out.append(tr)
    if tr[0] in FUNCS:
        nodes(tr[1], out); nodes(tr[2], out)
    return out

def tree_size(tr): return len(nodes(tr))
def tree_depth(tr):
    if tr[0] not in FUNCS: return 1
    return 1 + max(tree_depth(tr[1]), tree_depth(tr[2]))

def replace_random(tr, rng, new):
    ns = nodes(tr); tgt = ns[int(rng.integers(len(ns)))]
    def rec(t):
        if t is tgt: return new
        if t[0] in FUNCS: return (t[0], rec(t[1]), rec(t[2]))
        return t
    return rec(tr)

def mutate(tr, rng):
    if rng.random() < 0.6:
        child = replace_random(tr, rng, rand_tree(rng, 0, 3))
    else:
        ns = nodes(tr); tgt = ns[int(rng.integers(len(ns)))]
        if tgt[0] in FUNCS:
            new = (FUNCS[int(rng.integers(NF))], tgt[1], tgt[2])
        elif tgt[0] == 't':
            new = ('t', int(rng.integers(NT)))
        else:
            new = ('c', float(rng.choice([0.5, 1.0, 2.0])))
        def rec(t):
            if t is tgt: return new
            if t[0] in FUNCS: return (t[0], rec(t[1]), rec(t[2]))
            return t
        child = rec(tr)
    if tree_depth(child) > MAX_DEPTH or tree_size(child) > MAX_SIZE:
        return tr
    return child

def crossover(p1, p2, rng):
    s1 = nodes(p1)[int(rng.integers(tree_size(p1)))]
    s2 = nodes(p2)[int(rng.integers(tree_size(p2)))]
    child = replace_random(p1, rng, s2)
    if tree_depth(child) > MAX_DEPTH or tree_size(child) > MAX_SIZE:
        return p1
    return child

def thash(tr): return hash(tr)

def features(tr):
    ns = nodes(tr); sz = len(ns)
    tc = np.zeros(NT); fc = np.zeros(NF)
    for t in ns:
        if t[0] == 't': tc[t[1]] += 1
        elif t[0] in FUNCS: fc[FUNCS.index(t[0])] += 1
    probe = [max(-10.0, min(10.0, eval_tree(tr, s))) for s in PROBE_STATES]
    return np.concatenate(([sz, tree_depth(tr)], tc / sz, fc / sz, probe))

# ---------------- simulation ----------------
def simulate(inst, tr, rng, w=None):
    dem = inst.sample_demands(rng)
    cur, RQ, cost, fails, refills = 0, inst.Q, 0.0, 0, 0
    rq_at_refill = 0.0
    unserved = set(range(inst.nreq)); dist = inst.dist; edges = inst.edges; req = inst.req
    nreq = inst.nreq
    while unserved:
        bestval, bi = math.inf, -1
        b_near = b_far = b_w = b_cfh = 0
        for i in unserved:
            u, v, ew = edges[req[i]]
            near, far = (u, v) if dist[cur, u] <= dist[cur, v] else (v, u)
            cfh = dist[cur, near]
            ctd = min(dist[u, 0], dist[v, 0])
            s = (ew, cfh, ctd, inst.dem_mean[i], RQ, RQ / inst.Q, len(unserved) / nreq)
            val = eval_tree(tr, s, w)
            if val < bestval:
                bestval, bi = val, i
                b_near, b_far, b_w, b_cfh = near, far, ew, cfh
        u, v, _ = edges[req[bi]]
        cost += b_cfh + b_w
        d = dem[bi]
        if d > RQ:
            fails += 1
            cost += dist[b_near, 0] + dist[0, b_near]
            rq_at_refill += RQ; refills += 1
            RQ = inst.Q
        RQ -= d
        cur = b_far
        unserved.remove(bi)
    cost += dist[cur, 0]
    b1 = refills / nreq
    b2 = (rq_at_refill / (refills * inst.Q)) if refills else 1.0
    return cost, fails, b1, b2

# ---------------- evaluation helpers ----------------
class Eval:
    def __init__(self, pool, rng, batch=2):
        self.pool, self.rng, self.batch = pool, rng, batch
        self.sims = 0
    def __call__(self, tr, w=None):
        idx = self.rng.choice(len(self.pool), size=self.batch, replace=False)
        vals, b1s, b2s = [], [], []
        for j in idx:
            inst = self.pool[int(j)]
            c, f, b1, b2 = simulate(inst, tr, self.rng, w)
            self.sims += 1
            vals.append(c / inst.LB); b1s.append(b1); b2s.append(b2)
        return float(np.mean(vals)), float(np.mean(b1s)), float(np.mean(b2s))

def cell_of(b1, b2, g=8):
    return (min(g - 1, int(b1 * g)), min(g - 1, int(b2 * g)))

# ---------------- methods ----------------
def run_baseline(pool, rng, budget, evalf, p_xo=0.5, p_rep=0.1):
    P = 30
    pop = [rand_tree(rng, 0) for _ in range(P)]
    fit = [evalf(t)[0] for t in pop]
    hist = [(evalf.sims, min(fit))]
    while evalf.sims + evalf.batch * P <= budget:
        children = []
        for _ in range(P):
            def tour():
                ix = rng.integers(P, size=3)
                return pop[int(ix[np.argmin([fit[i] for i in ix])])]
            r = rng.random()
            if r < p_xo: c = crossover(tour(), tour(), rng)
            elif r < 1.0 - p_rep: c = mutate(tour(), rng)
            else: c = tour()
            children.append(c)
        cf = [evalf(t)[0] for t in children]
        bi = int(np.argmin(fit))
        children[0], cf[0] = pop[bi], fit[bi]  # elitism
        pop, fit = children, cf
        hist.append((evalf.sims, min(fit)))
    bi = int(np.argmin(fit))
    return {'best': pop[bi], 'best_fit': fit[bi], 'hist': hist, 'extra': {}}

def run_baldwin(pool, rng, budget, evalf):
    P = 30
    pop = [rand_tree(rng, 0) for _ in range(P)]
    wts = [np.ones(NT) for _ in range(P)]
    fit, pre_all, fit_all = [], [], []
    def learn_and_eval(t, w):
        f0, _, _ = evalf(t)                      # 2 sims: genetic (unlearned) quality
        inst = pool[int(rng.integers(len(pool)))]
        wcur = w.copy()
        c0 = simulate(inst, t, rng, wcur)[0]; evalf.sims += 1
        for _ in range(4):                       # 4 sims: within-lifetime hill-climb
            wn = wcur.copy(); k = int(rng.integers(NT))
            wn[k] *= 1.3 if rng.random() < 0.5 else 0.7
            c1 = simulate(inst, t, rng, wn)[0]; evalf.sims += 1
            if c1 < c0: wcur, c0 = wn, c1
        w[:] = wcur
        f1, _, _ = evalf(t, w)                   # 2 sims: post-learning fitness
        pre_all.append(f0); fit_all.append(f1)
        return f1
    for t, w in zip(pop, wts):
        fit.append(learn_and_eval(t, w))
    hist = [(evalf.sims, min(fit))]
    while evalf.sims + 9 * P <= budget:
        children, cw, cf = [], [], []
        for _ in range(P):
            def tour():
                ix = rng.integers(P, size=3)
                j = int(ix[np.argmin([fit[i] for i in ix])])
                return pop[j], wts[j]
            pt, pw = tour()
            r = rng.random()
            if r < 0.5:
                mt, _ = tour(); c = crossover(pt, mt, rng)
            elif r < 0.9: c = mutate(pt, rng)
            else: c = pt
            wn = pw.copy()
            f1 = learn_and_eval(c, wn)
            children.append(c); cw.append(wn); cf.append(f1)
        ob = int(np.argmin(fit))
        keep = (pop[ob], wts[ob], fit[ob])
        pop, wts, fit = children, cw, cf
        pop[0], wts[0], fit[0] = keep
        hist.append((evalf.sims, min(fit)))
    bi = int(np.argmin(fit))
    corr = float(np.corrcoef(pre_all, fit_all)[0, 1]) if len(pre_all) > 2 else float('nan')
    return {'best': pop[bi], 'weights': wts[bi].tolist(), 'best_fit': fit[bi],
            'hist': hist, 'extra': {'pre_post_corr': corr}}

def run_elf(pool, rng, budget, evalf, beta=1.0, proposal=False, surrogate=True, grid=8, nmin=20,
            reeval=False, hybrid=False):
    k, lam = 30, 120
    archive = {}   # cell -> (fit, tree, b1, b2)
    data_X, data_y, data_h = [], [], {}
    model = None
    prop_counts = {}   # (cell, block) -> count
    prop_success = {}  # cell -> success count
    prop_fired = 0
    hist = []
    gen = 0
    def blocks_of(tr):
        out = set()
        for t in nodes(tr):
            if t[0] in FUNCS:
                for ch in (t[1], t[2]):
                    if ch[0] in ('t', 'c'):
                        out.add((t[0], ch[0], ch[1]))
        return out
    def make_block(b):
        leaf = ('t', b[2]) if b[1] == 't' else ('c', b[2])
        return (b[0], leaf, ('c', 1.0))
    def guided_mutate(tr, cell):
        nonlocal prop_fired
        if proposal and prop_success.get(cell, 0) >= nmin and rng.random() < 0.3:
            vocab = [(b, c) for (cl, b), c in prop_counts.items() if cl == cell]
            if vocab:
                prop_fired += 1
                bs, cs = zip(*vocab)
                p = np.array(cs, float) + 1.0; p /= p.sum()
                b = bs[int(rng.choice(len(bs), p=p))]
                child = replace_random(tr, rng, make_block(b))
                if tree_depth(child) <= MAX_DEPTH and tree_size(child) <= MAX_SIZE:
                    return child
        return mutate(tr, rng)
    # init archive with random individuals
    init = [rand_tree(rng, 0) for _ in range(k)]
    for t in init:
        f, b1, b2 = evalf(t)
        c = cell_of(b1, b2, grid)
        if c not in archive or f < archive[c][0]:
            archive[c] = (f, t, b1, b2)
        data_X.append(features(t)); data_y.append(f); data_h[thash(t)] = len(data_y) - 1
    hist.append((evalf.sims, min(v[0] for v in archive.values())))
    occ_hist = [len(archive)]
    pool_hist = [len(archive)]
    cohort = []
    while True:
        do_re = reeval and (gen + 1) % 10 == 0
        need = evalf.batch * k + (evalf.batch * len(archive) if do_re else 0)
        if evalf.sims + need > budget: break
        gen += 1
        if do_re:
            for c in list(archive.keys()):
                f, b1, b2 = evalf(archive[c][1])
                archive[c] = (f, archive[c][1], b1, b2)
        cells = list(archive.keys())
        parent_pool = [archive[c][1] for c in cells]
        if hybrid: parent_pool = parent_pool + cohort
        parents = [parent_pool[int(rng.integers(len(parent_pool)))] for _ in range(lam)]
        offs, off_par, seen = [], [], set()
        for i in range(lam):
            p = parents[i]
            r = rng.random()
            if r < 0.4:
                p2 = parents[int(rng.integers(lam))]
                c = crossover(p, p2, rng)
            else:
                c = guided_mutate(p, cells[i % len(cells)])
            h = thash(c)
            if h in seen: continue
            seen.add(h); offs.append(c); off_par.append(p)
        if surrogate and len(data_y) >= 40:
            if model is None or gen % 5 == 0:
                model = RandomForestRegressor(n_estimators=12, min_samples_leaf=2,
                                              random_state=0, n_jobs=1)
                model.fit(np.array(data_X), np.array(data_y))
            X = np.array([features(t) for t in offs])
            preds = np.array([est.predict(X) for est in model.estimators_])
            mu, sd = preds.mean(0), preds.std(0)
            score = -mu + beta * sd
            sel = np.argsort(-score)[:k]
        else:
            sel = rng.choice(len(offs), size=min(k, len(offs)), replace=False)
        for si in sel:
            t = offs[int(si)]; f, b1, b2 = evalf(t)
            cohort.append(t)
            c = cell_of(b1, b2, grid)
            old = archive.get(c)
            if old is None or f < old[0]:
                archive[c] = (f, t, b1, b2)
                if proposal:
                    newb = blocks_of(t) - blocks_of(off_par[int(si)])
                    for b in newb:
                        prop_counts[(c, b)] = prop_counts.get((c, b), 0) + 1
                    prop_success[c] = prop_success.get(c, 0) + 1
            h = thash(t)
            if h in data_h:
                data_y[data_h[h]] = f
            else:
                data_X.append(features(t)); data_y.append(f); data_h[h] = len(data_y) - 1
        hist.append((evalf.sims, min(v[0] for v in archive.values())))
        occ_hist.append(len(archive))
        pool_hist.append(len(parent_pool))
        cohort = cohort[-k:]
    best = min(archive.values(), key=lambda v: v[0])
    return {'best': best[1], 'best_fit': best[0], 'hist': hist,
            'extra': {'occupied_cells': len(archive), 'gens': gen, 'prop_fired': prop_fired,
                      'occ_hist': occ_hist, 'pool_hist': pool_hist,
                      'archive': [(c, v[0]) for c, v in archive.items()]}}

# ---------------- test protocol ----------------
def test_matrix():
    cells = []
    for n in (12, 24):
        for cv in (0.2, 0.45):
            for tight in (0.4, 0.25):
                cells.append((n, cv, tight))
    return cells

def evaluate_test(best, weights=None):
    out = []
    for ci, (n, cv, tight) in enumerate(test_matrix()):
        vals = []
        for j in range(2):
            inst = Instance(n, 0.5, cv, tight, seed=1000 + ci * 10 + j)
            for r in range(3):
                rng = np.random.default_rng(5000 + ci * 100 + j * 10 + r)
                w = np.array(weights) if weights is not None else None
                c, f, _, _ = simulate(inst, best, rng, w)
                vals.append(c / inst.LB)
        out.append(float(np.mean(vals)))
    return out

# ---------------- orchestration ----------------
def main():
    budget = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    seeds = [int(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else [42, 43, 44]
    methods = sys.argv[3].split(',') if len(sys.argv) > 3 else \
        ['baseline', 'baldwin', 'elf_greedy', 'elf_min', 'elf_full']
    pool = [Instance(12, 0.5, 0.2, 0.4, seed=100 + i) for i in range(4)]
    results = []
    for m in methods:
        for sd in seeds:
            t0 = time.time()
            rng = np.random.default_rng(sd)
            batch = 3 if m in ('baseline3', 'baseline3_match', 'elf_min4', 'elf_greedy4') else 2
            evalf = Eval(pool, rng, batch=batch)
            if m == 'baseline':
                r = run_baseline(pool, rng, budget, evalf)
            elif m == 'baseline3':
                r = run_baseline(pool, rng, budget, evalf)
            elif m == 'baseline3_match':
                r = run_baseline(pool, rng, budget, evalf, p_xo=0.4, p_rep=0.0)
            elif m == 'elf_min4':
                r = run_elf(pool, rng, budget, evalf, beta=0.3, grid=4, reeval=True, hybrid=True)
            elif m == 'elf_greedy4':
                r = run_elf(pool, rng, budget, evalf, beta=0.0, grid=4, reeval=True, hybrid=True)
            elif m == 'baldwin':
                r = run_baldwin(pool, rng, budget, evalf)
            elif m == 'elf_greedy':
                r = run_elf(pool, rng, budget, evalf, beta=0.0, proposal=False)
            elif m == 'elf_min':
                r = run_elf(pool, rng, budget, evalf, beta=1.0, proposal=False)
            elif m == 'elf_full':
                r = run_elf(pool, rng, budget, evalf, beta=1.0, proposal=True)
            elif m == 'elf_greedy2':
                r = run_elf(pool, rng, budget, evalf, beta=0.0, grid=4)
            elif m == 'elf_min2':
                r = run_elf(pool, rng, budget, evalf, beta=0.3, grid=4)
            elif m == 'elf_full2':
                r = run_elf(pool, rng, budget, evalf, beta=0.3, grid=4, proposal=True, nmin=5)
            elif m == 'handcrafted':
                r = {'best': ('+', ('t', 1), ('t', 2)), 'best_fit': None,
                     'hist': [], 'extra': {}}
            wall = time.time() - t0
            tv = evaluate_test(r['best'], r.get('weights'))
            rec = {'method': m, 'seed': sd, 'train_sims': evalf.sims,
                   'train_best_fit': r['best_fit'], 'wall_s': round(wall, 2),
                   'test_cells': tv, 'test_mean': float(np.mean(tv)),
                   'test_worst': float(np.max(tv)), 'extra': r['extra'],
                   'hist': r['hist']}
            results.append(rec)
            print(f"{m:11s} seed={sd} sims={evalf.sims:5d} train={r['best_fit'] if r['best_fit'] is None else round(r['best_fit'],4)} "
                  f"test_mean={rec['test_mean']:.4f} worst={rec['test_worst']:.4f} wall={wall:.1f}s "
                  f"extra={ {k:v for k,v in r['extra'].items() if k!='archive'} }", flush=True)
    outname = sys.argv[4] if len(sys.argv) > 4 else 'results.json'
    with open(outname, 'w') as f:
        json.dump({'budget': budget, 'test_matrix': test_matrix(), 'results': results}, f, indent=1)
    print('saved', outname)

if __name__ == '__main__':
    main()
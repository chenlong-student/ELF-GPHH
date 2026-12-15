import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / 'benchmarks'
SETS = {'gdb': 'gdb', 'val': 'bccm', 'egl': 'eglese'}


def parse_dat(path):
    spec, req, nonreq = {}, [], []
    section = None
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith('('):
            m = re.match(r'\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*coste\s*([\d.]+)'
                         r'(?:\s*demanda\s*([\d.]+))?', line)
            u, v, c = int(m[1]) - 1, int(m[2]) - 1, float(m[3])
            d = float(m[4]) if m[4] else 0.0
            (req if section == 'req' else nonreq).append((u, v, c, d))
        elif ':' in line:
            k, v = line.split(':', 1)
            k, v = k.strip(), v.strip()
            if k == 'LISTA_ARISTAS_REQ':
                section = 'req'
            elif k == 'LISTA_ARISTAS_NOREQ':
                section = 'nonreq'
            else:
                spec[k] = v
    return spec, req, nonreq


class BenchInstance:
    """CARPLIB instance adapted to the elf_experiment simulate/Eval interface.

    Convention declarations (vs synthetic probe): depot = file node 1 -> 0;
    servicing cost = traversing cost = listed coste; file CAPACIDAD maps to
    tight=0.4, other tight cells scale Q proportionally; demand realizations
    use the probe formula with the cell cv.
    """

    def __init__(self, path, cv, tight):
        spec, req, nonreq = parse_dat(path)
        assert int(spec['DEPOSITO']) == 1
        self.name = spec['NOMBRE']
        self.n = int(spec['VERTICES'])
        self.cv = cv
        alled = sorted(req + nonreq)
        self.edges = [(u, v, c) for (u, v, c, d) in alled]
        self.req = [i for i, e in enumerate(alled) if e[3] > 0]
        self.dem_mean = np.array([alled[i][3] for i in self.req])
        self.nreq = len(self.req)
        self.Q = float(spec['CAPACIDAD']) * tight / 0.4
        dist = np.full((self.n, self.n), np.inf)
        np.fill_diagonal(dist, 0.0)
        for u, v, c in self.edges:
            dist[u, v] = dist[v, u] = c
        for k in range(self.n):
            dist = np.minimum(dist, dist[:, k:k + 1] + dist[k:k + 1, :])
        self.dist = dist
        self.LB = float(sum(self.edges[i][2] for i in self.req)
                        + sum(min(dist[self.edges[i][0], 0],
                                  dist[self.edges[i][1], 0]) for i in self.req))
        self.ub = float(spec['COMENTARIO'].split()[0])

    def sample_demands(self, rng):
        d = self.dem_mean * np.maximum(0.1, 1.0 + self.cv * rng.standard_normal(self.nreq))
        return np.minimum(d, 0.95 * self.Q)


def set_files(setname):
    files = sorted((ROOT / SETS[setname]).glob('*.dat'))
    return sorted(files, key=lambda p: int(parse_dat(p)[0]['VERTICES']))
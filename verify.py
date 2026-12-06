# -*- coding: utf-8 -*-
"""
How Many Portfolios Reveal a Jump Structure?
Identification of Atomic Levy Measures from Finitely Many Portfolio Laws
-- numerical verification script (Section 9 of the paper).

Author: Asifur Rahaman (ORCID 0009-0005-0653-7970)
License: MIT

These checks guard against errors in statements; they do not replace the proofs.
Each block (A)-(K) corresponds to the item of the same letter in Section 9.
All randomness is seeded (NumPy seed 20261114; Python random seed 7 in check G).

Run:  python verify.py
"""
import itertools
from collections import Counter
from fractions import Fraction as Fr

import numpy as np
from scipy.optimize import linprog

rng = np.random.default_rng(20261114)
TOL = 1e-9

"""## Helpers: projections, general position, polygon construction, candidate set and identified set (Section 7)"""

def vis(atoms, w, dec=11):
    """Visible projected measure of sum q delta_x along w, as a Counter."""
    c = Counter()
    for x, q in atoms:
        y = round(float(w @ x), dec)
        if abs(y) > 1e-7:
            c[y] += q
    return {k: round(v, 8) for k, v in c.items()}


def full(atoms, w, dec=11):
    c = Counter()
    for x, q in atoms:
        c[round(float(w @ x), dec) + 0.0] += q
    return {k: round(v, 8) for k, v in c.items()}


def min_sv(W):
    """Smallest |det| over all d-subsets of unit-normalised rows (general-position test)."""
    d = W.shape[1]
    nr = np.linalg.norm(W, axis=1, keepdims=True)
    if (nr == 0).any():
        return 0.0
    U = W / nr
    idx = np.array(list(itertools.combinations(range(len(W)), d)))
    return float(np.min(np.abs(np.linalg.det(U[idx]))))


def polygon(M, c):
    return [c + np.array([np.cos(np.pi * i / M), np.sin(np.pi * i / M)]) for i in range(2 * M)]


def polygon_dirs(M):
    return [np.array([np.cos(np.pi * (2 * r + 1) / (2 * M)), np.sin(np.pi * (2 * r + 1) / (2 * M))])
            for r in range(M)]


def lift(atoms2, dirs2, d):
    emb = lambda p: np.concatenate([p, np.zeros(d - 2)])
    atoms = [(emb(x), q) for x, q in atoms2]
    W = []
    for u in dirs2:
        B = [emb(u)] + [np.eye(d)[k] for k in range(2, d)]
        for _ in range(d - 1):
            W.append(sum(rng.normal() * b for b in B))
    return atoms, np.array(W)


def candidates(W, obs):
    """Candidate set C from observed visible atoms (Section 7). W must span R^d."""
    d = W.shape[1]
    J = list(min(itertools.combinations(range(len(W)), d),
                 key=lambda S: np.linalg.cond(W[list(S)])))   # best-conditioned basis
    Tinv = np.linalg.inv(W[J])
    Abar = [sorted(set(obs[j]) | {0.0}) for j in range(len(W))]
    C = []
    for a in itertools.product(*[Abar[j] for j in J]):
        y = Tinv @ np.array(a)
        if np.linalg.norm(y) < 1e-7:
            continue
        if all(min(abs(float(W[j] @ y) - t) for t in Abar[j]) < 1e-6 for j in range(len(W))):
            if not any(np.linalg.norm(y - z) < 1e-6 for z in C):
                C.append(y)
    return C


def system(W, obs, C):
    rows, b = [], []
    for j, w in enumerate(W):
        for a, mass in obs[j].items():
            rows.append([1.0 if abs(float(w @ y) - a) < 1e-6 else 0.0 for y in C])
            b.append(mass)
    return np.array(rows), np.array(b)


def identified_set_ranges(W, obs):
    """Return C and [min,max] of p_y over the polytope {p>=0: Mp=b}."""
    C = candidates(W, obs)
    M, b = system(W, obs, C)
    rngs = []
    for k in range(len(C)):
        c = np.zeros(len(C)); c[k] = 1.0
        lo = linprog(c, A_eq=M, b_eq=b, bounds=[(0, None)] * len(C), method="highs")
        hi = linprog(-c, A_eq=M, b_eq=b, bounds=[(0, None)] * len(C), method="highs")
        rngs.append((lo.fun, -hi.fun))
    return C, M, b, rngs


def is_singleton(rngs):
    return all(hi - lo < 1e-7 for lo, hi in rngs)

"""## Results container and timer"""

results = {}
import time, sys
_t0 = time.time()

"""## (A) Lévy worst-case sharpness — Theorem 4.1(b)"""

# (A) Levy sharpness, Thm 4.1(b)
ok = True
for N in range(1, 7):
    for d in range(2, 6):
        P = polygon(N + 1, np.array([-1.0, 0.0]))
        nu = [(P[i], 1) for i in range(0, 2 * N + 2, 2) if i != 0]
        nup = [(P[i], 1) for i in range(1, 2 * N + 2, 2)]
        nu, W = lift(nu, polygon_dirs(N + 1), d)
        nup = [(np.concatenate([x[:2], np.zeros(d - 2)]), q) for x, q in
               [(P[i], 1) for i in range(1, 2 * N + 2, 2)]]
        ok &= len(W) == (N + 1) * (d - 1) and min_sv(W) > 1e-8
        ok &= all(vis(nu, w) == vis(nup, w) for w in W)
        w0 = rng.normal(size=d)
        ok &= vis(nu, w0) != vis(nup, w0)
results["A  Levy worst-case sharpness (24 cases)"] = ok
print(f"[{time.time()-_t0:6.1f}s]", list(results)[-1], flush=True)

"""## (B) Finite and restricted sharpness — Theorem 4.1(a), Theorem 4.7"""

# (B) Finite sharpness, Thm 4.1(a); also restricted Levy sharpness, Thm 4.7
ok = True
for N in range(1, 7):
    for d in range(2, 6):
        P = polygon(N, np.zeros(2))
        mu = [(P[i], 1) for i in range(0, 2 * N, 2)]
        mup = [(P[i], 1) for i in range(1, 2 * N, 2)]
        mu, W = lift(mu, polygon_dirs(N), d)
        mup = [(np.concatenate([x, np.zeros(d - 2)]), q) for x, q in mup]
        ok &= len(W) == N * (d - 1) and (len(W) < d or min_sv(W) > 1e-8)
        ok &= all(full(mu, w) == full(mup, w) for w in W)
        ok &= all(vis(mu, w) == vis(mup, w) for w in W)          # both in A_N
        ok &= all(np.linalg.norm(x) > 0.5 for x, _ in mu + mup)
results["B  finite + restricted-Levy sharpness (24 cases)"] = ok
print(f"[{time.time()-_t0:6.1f}s]", list(results)[-1], flush=True)

"""## (C) Design confounds — Theorem 5.1"""

# (C) Design confounds, Thm 5.1, unrestricted and translated (restricted) versions
ok = True; cnt = 0
for K in (2, 3, 4):
    for d in range(2, 6):
        for _ in range(5):
            W = rng.normal(size=(K * (d - 1), d))
            V = [np.linalg.svd(np.vstack([W[r*(d-1):(r+1)*(d-1)], np.zeros((1, d))]))[2][-1]
                 for r in range(K)]
            lam = rng.uniform(1, 2, K)
            for shift in (np.zeros(d), rng.normal(size=d)):
                pts = {S: shift + sum((lam[r] * V[r] for r in S), np.zeros(d))
                       for k in range(K + 1) for S in itertools.combinations(range(K), k)}
                ev = [(x, 1) for S, x in pts.items() if len(S) % 2 == 0 and np.linalg.norm(x) > 1e-9]
                od = [(x, 1) for S, x in pts.items() if len(S) % 2 == 1]
                ok &= all(vis(ev, w) == vis(od, w) for w in W)
                if shift.any():
                    ok &= len(ev) == len(od) == 2 ** (K - 1)
            cnt += 1
results[f"C  design confounds, plain and translated ({cnt} sets)"] = ok
print(f"[{time.time()-_t0:6.1f}s]", list(results)[-1], flush=True)

"""## (D) Failure at m = d — Theorem 6.1(ii)"""

# (D) Two-sided failure at m = d, Thm 6.1(ii) Case 1
ok = True
for d in range(2, 6):
    for _ in range(20):
        W = rng.normal(size=(d, d)); T = W
        n = rng.integers(1, 5)
        X = rng.normal(size=(n, d)); q = rng.uniform(0.5, 2, n)
        nu = list(zip(X, q))
        u = T @ X[0]
        nup = list(zip(X[1:], q[1:])) + [(np.linalg.solve(T, u[i] * np.eye(d)[i]), q[0]) for i in range(d)]
        ok &= all(vis(nu, w) == vis(nup, w) for w in W)
results["D  d directions never suffice generically (80 cases)"] = ok
print(f"[{time.time()-_t0:6.1f}s]", list(results)[-1], flush=True)

"""## (E) Generic recovery with d + 1 directions — Theorem 6.1(iii)"""

# (E) Generic recovery with d+1 directions, Thm 6.1(iii) + algorithm
ok = True
for d in (2, 3, 4):
    for N in range(1, 9):
        for _ in range(5):
            X = rng.normal(size=(N, d)); q = rng.uniform(0.5, 2, N)
            W = rng.normal(size=(d + 1, d))
            obs = [vis(list(zip(X, q)), w) for w in W]
            C, M, b, rr = identified_set_ranges(W, obs)
            ok &= len(C) == N and is_singleton(rr)
            for k, x in enumerate(X):
                i = int(np.argmin([np.linalg.norm(x - y) for y in C]))
                ok &= np.linalg.norm(x - C[i]) < 1e-6 and abs(rr[i][0] - q[k]) < 1e-6
results["E  generic recovery, d+1 directions (120 cases)"] = ok
print(f"[{time.time()-_t0:6.1f}s]", list(results)[-1], flush=True)

"""## (F) Exact support recovery at the worst-case threshold"""

# (F) Worst-case recovery in exact rational arithmetic
def exact_ok(d, N):
    m = (N + 1) * (d - 1) + 1
    while True:  # greedy: add integer directions keeping general position
        W = []
        for _ in range(2000):
            c = tuple(int(v) for v in rng.integers(-3, 4, d))
            if any(c) and (len(W) + 1 < d or min_sv(np.array(W + [c], float)) > 1e-8):
                W.append(c)
            if len(W) == m:
                break
        if len(W) == m:
            break
    Wf = np.array(W, float)
    pts = set()
    while len(pts) < N:
        p = tuple(int(v) for v in rng.integers(-2, 3, d))
        if any(p):
            pts.add(p)
    pts = sorted(pts)
    dot = lambda w, x: sum(Fr(a) * b for a, b in zip(w, x))
    Abar = [{dot(w, x) for x in pts} | {Fr(0)} for w in W]
    J = None
    for S in itertools.combinations(range(len(W)), d):
        if round(np.linalg.det(Wf[list(S)])) != 0:
            J = list(S); break
    A = [[Fr(v) for v in W[j]] for j in J]
    def solve(rhs):  # Gauss-Jordan over Q
        Mx = [row[:] + [r] for row, r in zip(A, rhs)]
        for c in range(d):
            p = next(r for r in range(c, d) if Mx[r][c] != 0)
            Mx[c], Mx[p] = Mx[p], Mx[c]
            Mx[c] = [v / Mx[c][c] for v in Mx[c]]
            for r in range(d):
                if r != c and Mx[r][c] != 0:
                    Mx[r] = [a - Mx[r][c] * b for a, b in zip(Mx[r], Mx[c])]
        return tuple(Mx[r][d] for r in range(d))
    C = set()
    for a in itertools.product(*[sorted(Abar[j]) for j in J]):
        y = solve(list(a))
        if any(y) and all(dot(w, y) in Abar[j] for j, w in enumerate(W)):
            C.add(y)
    return C == {tuple(Fr(v) for v in p) for p in pts}
ok = all(exact_ok(int(rng.integers(2, 4)), int(rng.integers(1, 5))) for _ in range(400))
results["F  exact support recovery at m_wc (400 trials)"] = ok
print(f"[{time.time()-_t0:6.1f}s]", list(results)[-1], flush=True)

"""## (G) Restricted threshold — Theorem 4.7"""

# (G) Restricted competitors, Thm 4.7: exhaustive small search in the plane, N=2, |W|=3
def restricted_search(trials=6000):
    dirs = [(a, b) for a in range(-3, 4) for b in range(-3, 4) if (a, b) != (0, 0)]
    grid = [(a, b) for a in range(-4, 5) for b in range(-4, 5) if (a, b) != (0, 0)]
    dot = lambda w, x: w[0] * x[0] + w[1] * x[1]
    def v(atoms, w):
        o = {}
        for x, q in atoms:
            y = dot(w, x)
            if y != 0:
                o[y] = o.get(y, 0) + q
        return o
    import random
    random.seed(7); bad = 0
    for _ in range(trials):
        W = random.sample(dirs, 3)
        if any(W[i][0]*W[j][1]-W[i][1]*W[j][0] == 0 for i in range(3) for j in range(i)):
            continue
        xs = random.sample(grid, 2); qs = random.choice([(1, 1), (1, 2), (2, 3)])
        nu = list(zip(xs, map(Fr, qs)))
        A = [{dot(w, x) for x in xs} | {0} for w in W]
        u, w2 = W[0], W[1]; det = u[0]*w2[1]-u[1]*w2[0]
        C = [y for a in A[0] for b in A[1]
             for y in [(Fr(a*w2[1]-b*u[1], det), Fr(u[0]*b-w2[0]*a, det))]
             if y != (0, 0) and dot(W[2], y) in A[2]]
        tgt = [v(nu, w) for w in W]
        for k in (1, 2):
            for S in itertools.combinations(C, k):
                for ps in itertools.product([Fr(i, 2) for i in range(1, 9)], repeat=k):
                    cand = list(zip(S, ps))
                    if all(v(cand, w) == tgt[j] for j, w in enumerate(W)) and \
                       sorted(cand) != sorted(((Fr(x[0]), Fr(x[1])), q) for x, q in nu):
                        bad += 1
    return bad == 0
results["G  restricted threshold N(d-1)+1, exhaustive plane search"] = restricted_search()
print(f"[{time.time()-_t0:6.1f}s]", list(results)[-1], flush=True)

"""## (H) Identified set — Theorem 7.2, Corollary 7.3, Example 7.6"""

# (H) Certificate (Thm 7.2) on the hexagon example and weight-independence (Cor 7.3)
P = polygon(3, np.array([-1.0, 0.0]))
nu = [(P[i], 1.0) for i in (2, 4)]
W = np.array(polygon_dirs(3))
obs = [vis(nu, w) for w in W]
C, M, b, rr = identified_set_ranges(W, obs)
hex_ok = (not is_singleton(rr))
odd = [P[i] for i in (1, 3, 5)]
hex_ok &= all(any(np.linalg.norm(o - y) < 1e-6 for y in C) for o in odd)
W4 = np.vstack([W, rng.normal(size=(1, 2))])
C4, M4, b4, rr4 = identified_set_ranges(W4, [vis(nu, w) for w in W4])
hex_ok &= is_singleton(rr4)
results[f"H1 hexagon: |C|={len(C)}, identified set not a point; 4th direction certifies"] = hex_ok
print(f"[{time.time()-_t0:6.1f}s]", list(results)[-1], flush=True)
ok = True; cases = 0
for d in (2, 3):
    for _ in range(60):
        N = int(rng.integers(2, 5))
        X = [np.array(p, float) for p in
             {tuple(int(t) for t in rng.integers(-2, 3, d)) for _ in range(N)} if any(p)]
        if not X:
            continue
        m = int(rng.integers(d, (len(X) + 1) * (d - 1) + 2))
        W = rng.integers(-2, 3, size=(m, d)).astype(float)
        if np.linalg.matrix_rank(W) < d:
            continue
        verdicts = set()
        for _ in range(3):
            q = rng.uniform(0.3, 3, len(X))
            _, _, _, rr = identified_set_ranges(W, [vis(list(zip(X, q)), w) for w in W])
            verdicts.add(is_singleton(rr))
        ok &= len(verdicts) == 1; cases += 1
results[f"H2 verdict independent of intensities ({cases} support/W pairs x 3 weights)"] = ok
print(f"[{time.time()-_t0:6.1f}s]", list(results)[-1], flush=True)

"""## (I) Swap confound — Theorem 6.4(b)"""

# (I) Restricted generic: two equal intensities defeat d directions even within A_N (Thm 6.4(b), Remark 6.5)
ok = True
for d in range(2, 6):
    for _ in range(20):
        T = rng.normal(size=(d, d)); X = rng.normal(size=(3, d)); q = [1.0, 1.0, 1.7]
        U = X @ T.T
        y1 = U[0].copy(); y1[0] = U[1][0]; y2 = U[1].copy(); y2[0] = U[0][0]
        nup = [(np.linalg.solve(T, y1), 1.0), (np.linalg.solve(T, y2), 1.0), (X[2], 1.7)]
        ok &= all(vis(list(zip(X, q)), w) == vis(nup, w) for w in T)
results["I  equal-intensity swap confound within A_N at m = d (80 cases)"] = ok
print(f"[{time.time()-_t0:6.1f}s]", list(results)[-1], flush=True)

"""## (J) Minimum-intensity recovery — Theorem 7.4"""

# (J) Minimum-intensity (l1) recovery below the unrestricted threshold, Thm 7.4
def l1_recover(W, nu):
    obs = [vis(nu, w) for w in W]
    C = candidates(W, obs)
    M, b = system(W, obs, C)
    r = linprog(np.ones(len(C)), A_eq=M, b_eq=b, bounds=[(0, None)] * len(C), method="highs")
    rec = [(C[k], r.x[k]) for k in range(len(C)) if r.x[k] > 1e-7]
    if len(rec) != len(nu):
        return False, len(C)
    good = all(any(np.linalg.norm(x - y) < 1e-6 and abs(p - q) < 1e-6 for y, p in rec) for x, q in nu)
    return good, len(C)
ok = True; nontriv = 0; trials = 0
for _ in range(300):
    d = int(rng.integers(2, 4)); N = int(rng.integers(1, 5))
    m = N * (d - 1) + 1
    if m < d:
        m = d
    while True:
        W = rng.integers(-2, 3, size=(m, d)).astype(float)
        if (W != 0).any(axis=1).all() and min_sv(W) > 1e-8:
            break
    pts = {tuple(int(t) for t in rng.integers(-2, 3, d)) for _ in range(N)}
    X = [np.array(p, float) for p in pts if any(p)]
    if not X:
        continue
    nu = list(zip(X, rng.uniform(0.5, 2, len(X))))
    good, nC = l1_recover(W, nu)
    ok &= good; trials += 1; nontriv += nC > len(X)
results[f"J  min-intensity LP recovery at N(d-1)+1 ({trials} trials, {nontriv} with spurious candidates)"] = ok
print(f"[{time.time()-_t0:6.1f}s]", list(results)[-1], flush=True)
P = polygon(3, np.array([-1.0, 0.0]))
good, _ = l1_recover(np.array(polygon_dirs(3)), [(P[i], 1.0) for i in (2, 4)])
results["J' hexagon: LP selects nu, not the 3-atom confound"] = good
print(f"[{time.time()-_t0:6.1f}s]", list(results)[-1], flush=True)

"""## (K) Restricted generic dichotomy — Theorem 6.4"""

# (K) Thm 6.4(a): d generic directions identify nu within A_N when nu has N atoms with
#     pairwise distinct intensities; with two equal intensities a competitor in A_N exists.
def competitors_within(W, nu, N):
    obs = [vis(nu, w) for w in W]
    C = candidates(W, obs); M, b = system(W, obs, C)
    supp = {k for k, y in enumerate(C) if any(np.linalg.norm(y - x) < 1e-6 for x, _ in nu)}
    alts = 0
    for r in range(1, N + 1):
        for S in itertools.combinations(range(len(C)), r):
            p, *_ = np.linalg.lstsq(M[:, S], b, rcond=None)
            if np.linalg.norm(M[:, S] @ p - b) < 1e-7 and (p > 1e-9).all():
                if set(S) != supp or np.linalg.matrix_rank(M[:, S]) < r:
                    alts += 1
    return alts
ok_dist = True; ok_eq = True; n = 0
for d, N in ((2, 2), (2, 3), (3, 2)):
    for _ in range(15):
        W = rng.normal(size=(d, d)); X = rng.normal(size=(N, d))
        ok_dist &= competitors_within(W, list(zip(X, rng.permutation(np.arange(1, N + 1) * 0.7))), N) == 0
        q = np.full(N, 1.3); q[-1] = 2.1 if N > 2 else 1.3
        ok_eq &= competitors_within(W, list(zip(X, q)), N) > 0
        n += 1
results[f"K  d generic directions within A_N: distinct intensities identified, equal not ({n} configs)"] = ok_dist and ok_eq

"""## Summary"""

for k, v in results.items():
    print(("PASS " if v else "FAIL ") + k)
print("ALL PASSED" if all(results.values()) else "SOME FAILED")
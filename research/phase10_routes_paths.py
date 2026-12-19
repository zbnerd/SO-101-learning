"""10k. Shadow paths only. Planner.generate rechecks dynamics and swept boxes."""
import heapq
from unittest.mock import patch

import numpy as np


def length(a, b):
    return float(np.linalg.norm(a[:5] - b[:5]))


def trace(nodes, parent, j):
    chain = []
    while j:
        chain.append(nodes[j])
        j = parent[j]
    return chain[::-1]


def proposals(pl, x, goal, seed, n):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        q = x + (goal-x)*rng.random()
        q[:5] += rng.normal([0., -.19, 0., 0., 0.], [.14,.27,.25,.20,.14])
        q = np.clip(q, pl.p.lo, pl.p.hi)
        q[5] = x[5]
        yield q


def roadmap(pl, x, goal, seed):
    nodes = [x, goal, *proposals(pl, x, goal, seed, 16)]
    queue, best, parent = [(0., 0)], {0: 0.}, {}
    while queue:
        c, j = heapq.heappop(queue)
        if c > best[j]:
            continue
        if j == 1:
            return trace(nodes, parent, j)
        q = nodes[j]
        for k in np.argsort([length(q, y) for y in nodes])[1:7]:
            d = c + length(q, nodes[k])
            if d < best.get(k, np.inf) and pl.edge(q, nodes[k]):
                parent[k], best[k] = j, d
                heapq.heappush(queue, (d, k))
    return None


def tree(pl, x, goal, seed, method):
    nodes, parent, g = [x], [-1], [0.]
    incumbent = np.inf
    for sample in proposals(pl, x, goal, seed, 32):
        if method == "informed" and length(sample, x)+length(sample, goal) >= incumbent:
            continue
        j = int(np.argmin([length(z, sample) for z in nodes]))
        y = nodes[j] + (sample-nodes[j])*min(1., .45/max(length(sample,nodes[j]), 1e-12))
        if not pl.edge(nodes[j], y):
            continue
        if method == "rrt":
            nodes.append(y)
            parent.append(j)
            if length(y, goal) < .8 and pl.edge(y, goal):
                return trace(nodes, parent, len(nodes)-1) + [goal]
            continue
        near = [k for k, z in enumerate(nodes) if length(z, y) <= .65]
        cost = g[j] + length(nodes[j], y)
        for k in near:
            d = g[k] + length(nodes[k], y)
            if d < cost and pl.edge(nodes[k], y):
                cost, j = d, k
        nodes.append(y)
        parent.append(j)
        g.append(cost)
        for k in near:
            d = cost + length(y, nodes[k])
            if d < g[k] and pl.edge(y, nodes[k]):
                savings = g[k] - d
                parent[k] = len(nodes)-1
                stack = [k]
                while stack:
                    z = stack.pop()
                    g[z] -= savings
                    stack.extend(i for i, a in enumerate(parent) if a == z)
        if cost + length(y, goal) < incumbent and pl.edge(y, goal):
            incumbent = cost + length(y, goal)
    if method != "rrt":
        for i in np.argsort([g[j]+length(goal,z) for j,z in enumerate(nodes)]):
            if pl.edge(nodes[i], goal):
                return trace(nodes, parent, i) + [goal]
    return None


def refine(pl, x, target, seed, method):
    """Fixed-end gradient smoothing or stochastic perturbations of an approved chain."""
    initial, _, _ = pl.waypoints("B", 0, seed)
    if not initial or not all(pl.edge(a, b) for a,b in zip([x,*initial], initial)):
        return None
    chain = [x, initial[0], (initial[0]+target)/2, target]
    rng = np.random.default_rng(seed)
    def objective(q):
        return np.linalg.norm(np.diff(q, axis=0))**2 + np.linalg.norm(np.diff(q,2,axis=0))**2
    for _ in range(8):
        j = 1 + _%2
        step = .2*(chain[j-1]+chain[j+1]-2*chain[j])
        if method == "noise":
            step = np.r_[rng.normal(0, .055, 5), 0.]
        y = chain[j]+step
        tentative = [*chain[:j], y, *chain[j+1:]]
        if (np.all((pl.p.lo <= y) & (y <= pl.p.hi)) and objective(tentative) < objective(chain)
                and pl.edge(chain[j-1],y) and pl.edge(y,chain[j+1])):
            chain = tentative
    return chain[1:]


def compare(pl, seed):
    original = pl.waypoints
    def make(method, rise, seed):
        if method in ("A","B","C","D"):
            return original(method, rise, seed)
        direct, reason, top = original("A", rise, seed)
        if not direct:
            return direct, reason, top
        x, goal = pl.state.q, direct[-1]
        if method == "cartesian":
            chain = []
            prev = x
            for point in np.linspace(pl.tcp, np.r_[pl.goal_xy, top], 7)[1:-1]:
                prev = pl.ik(prev, point)
                if prev is None:
                    return None, "segment_ik", top
                chain.append(prev)
            chain.append(goal)
        elif method == "prm":
            chain = roadmap(pl, x, goal, seed)
        elif method in ("smooth","noise"):
            # Use the unpatched base planner to construct the raised route.
            with patch.object(pl, "waypoints", original):
                chain = refine(pl, x, goal, seed, method)
        else:
            chain = tree(pl, x, goal, seed, method)
        return chain, method if chain else "budget", top

    with patch.object(pl, "waypoints", make):
        for method in ("A","B","C","D","R192","cartesian","prm","rrt","star","informed","smooth","noise"):
            row, u, pts = pl.generate(method, seed)
            if method == "R192":
                row = dict(row,method=method)
            yield row, u, pts

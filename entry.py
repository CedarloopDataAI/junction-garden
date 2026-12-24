"""Junction Garden, a Cedarloop Data AI entry for Beat the Slime Mould.

AI-assisted implementation in Python 3.12 with NumPy, SciPy, Numba and Shapely.
Input consists exclusively of peaks and weighted points. Coordinates are in km.

The topology pass trades track length for catchment mass, short trips and
redundancy. A second pass moves the geometry while preserving the terminals.
A final pass adds short connections through dense neighborhoods. Trials differ
in their weights and fixed seeds.
"""

import itertools
import json
import math
import sys

import numpy as np
from numba import njit
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import Delaunay, QhullError, cKDTree
from scipy.spatial.distance import cdist
from shapely import MultiLineString, get_parts, node


def city_data(d):
    people = np.asarray(d["people"], dtype=float)
    pts = np.ascontiguousarray(people[:, :2])
    weights = people[:, 2] / people[:, 2].sum()
    peak = np.asarray(d["peaks"], dtype=float)
    # Sampling density varies along the east-west axis.
    width = np.median(cKDTree(pts).query(pts, k=2)[0][:, 1])
    return peak, pts, weights, width


def routes(P, X, w, dx):
    """Candidate corridors. Give credit only for newly covered population."""
    n = len(P)
    A = cdist(P, P)
    d = cdist(X, P)
    root = d.min(1) < 0.9994
    # A dense catchment should count more heavily when comparing path lengths.
    density = (d < 3.8).T @ w
    mass = 0.52 + 0.48 * np.minimum(1.7, density / density.mean())
    importance = np.outer(mass, mass)
    importance /= importance.sum() - importance.trace()
    importance = importance / (A + np.eye(n))
    order = np.argsort(A)
    candidates = np.zeros((n, n), dtype=bool)
    np.put_along_axis(candidates, order[:, 1:11], True, axis=1)
    # Keep the mesh bidirectional. A closed outer hull gives a feasible start.
    tri = Delaunay(P)
    active = np.zeros_like(candidates)
    for a, b, c in tri.simplices:
        active[a, b] = active[b, c] = active[c, a] = True
    active = active | active.T
    E = np.column_stack(np.where(np.triu(active | candidates | candidates.T, k=1)))
    E = np.ascontiguousarray(E)
    lengths = A[E[:, 0], E[:, 1]]
    dense = -np.sort(-w)
    level = dense[np.searchsorted(np.cumsum(dense), 0.57)]
    # Approximate marginal track needed to serve each point by an extension.
    price = 0.39 * dx * np.minimum(2.3, (w / level) ** 0.84)
    price[root] = 0
    cells = []
    starts = [0]
    for a, b in E:
        vec = P[b] - P[a]
        t = np.clip(((X - P[a]) @ vec) / (vec @ vec), 0, 1)
        err = X - (P[a] + t[:, None] * vec)
        benefit = (np.einsum("ij,ij->i", err, err) < 0.999**2) & ~root
        cells.extend(np.flatnonzero(benefit))
        starts.append(len(cells))
    return (
        E,
        lengths,
        active[E[:, 0], E[:, 1]],
        importance,
        price,
        np.array(starts),
        np.array(cells, dtype=np.int64),
        order,
    )


@njit
def bridge_cost(dist, neighbor, degree, tin, low, parent, progress, stack):
    # Tally links whose removal can separate two terminals.
    loss = 0.0
    n = len(degree)
    for i in range(n):
        if degree[i] < 1:
            return 1.0e9
        tin[i] = -1
        progress[i] = 0
    count = 1
    at = 0
    stack[0] = 0
    tin[0] = low[0] = 0
    parent[0] = -1
    while at >= 0:
        a = stack[at]
        if progress[a] == degree[a]:
            if at == 0:
                break
            b = parent[a]
            if low[a] > tin[b]:
                loss += dist[a, b]
            if low[a] < low[b]:
                low[b] = low[a]
            at -= 1
            continue
        b = neighbor[a, progress[a]]
        progress[a] += 1
        if b == parent[a]:
            continue
        if tin[b] != -1:
            if tin[b] < low[a]:
                low[a] = tin[b]
        else:
            parent[b] = a
            low[b] = tin[b] = count
            count += 1
            at += 1
            stack[at] = b
    return loss if count == n else 1.0e9


@njit
def average_trip(dist, unit, work):
    n = len(dist)
    for i in range(n):
        for j in range(n):
            work[i, j] = dist[i, j]
    for k in range(n):
        for i in range(n):
            x = work[i, k]
            if x < 1e5 and k != i:
                for j in range(n):
                    z = x + work[k, j]
                    if z < work[i, j]:
                        work[i, j] = z
    total = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            total += 2.0 * work[i, j] * unit[i, j]
    return total


@njit
def flip(e, E, lengths, prices, starts, cells, hit, used, dist, adj, deg):
    a, b = E[e]
    used[e] = not used[e]
    benefit = 0.0
    if used[e]:
        dist[a, b] = dist[b, a] = lengths[e]
        adj[a, deg[a]] = b
        adj[b, deg[b]] = a
        deg[a] += 1
        deg[b] += 1
        for j in range(starts[e], starts[e + 1]):
            u = cells[j]
            if hit[u] == 0:
                benefit += prices[u]
            hit[u] += 1
        return lengths[e], benefit
    else:
        dist[a, b] = dist[b, a] = 1e6
        for k in range(deg[a]):
            if adj[a, k] == b:
                deg[a] -= 1
                adj[a, k] = adj[a, deg[a]]
                break
        for k in range(deg[b]):
            if adj[b, k] == a:
                deg[b] -= 1
                adj[b, k] = adj[b, deg[b]]
                break
        for j in range(starts[e], starts[e + 1]):
            u = cells[j]
            hit[u] -= 1
            if hit[u] == 0:
                benefit -= prices[u]
        return -lengths[e], benefit


@njit
def tour(
    E,
    lengths,
    initial,
    unit,
    prices,
    starts,
    cells,
    order,
    seed,
    steps,
    factor,
    goal,
    risk,
):
    """Temperature search on connected subgraphs. Length units are km."""
    n = len(unit)
    np.random.seed(seed)
    used = np.zeros(len(E), np.bool_)
    hit = np.zeros(len(prices), np.int64)
    ids = np.full((n, n), -1, np.int64)
    dist = np.full((n, n), 1e6)
    work = np.empty_like(dist)
    tin, low, parent, progress, stack, deg = np.zeros((6, n), np.int64)
    adj = np.zeros((n, n), np.int64)
    todo = np.empty(4, np.int64)
    total = credit = 0.0
    for i in range(n):
        dist[i, i] = 0
    for e in range(len(E)):
        a, b = E[e]
        ids[a, b] = ids[b, a] = e
        if initial[e]:
            inc, bonus = flip(
                e, E, lengths, prices, starts, cells, hit, used, dist, adj, deg
            )
            total += inc
            credit += bonus
    best = used.copy()
    bestscore = energy = 1e10
    for turn in range(steps):
        # Change one corridor, move an endpoint, or exchange two corridor ends.
        op = np.random.random()
        size = 0
        if op < 0.35:
            todo[0] = np.random.randint(len(E))
            size = 1
        else:
            a = np.random.randint(n)
            b = adj[a, np.random.randint(deg[a])]
            c = order[a, np.random.randint(1, min(11, n))]
            if b == c:
                continue
            todo[0] = ids[a, b]
            if op < 0.71:
                if np.random.random() < 0.42:
                    todo[1] = ids[b, c]
                else:
                    todo[1] = ids[a, c]
                if todo[1] < 0 or used[todo[1]]:
                    continue
                size = 2
            else:
                d = adj[c, np.random.randint(deg[c])]
                if d == a or d == b:
                    continue
                todo[1] = ids[c, d]
                if np.random.random() < 0.5:
                    todo[2], todo[3] = ids[a, c], ids[b, d]
                else:
                    todo[2], todo[3] = ids[a, d], ids[b, c]
                if todo[2] < 0 or todo[3] < 0 or used[todo[2]] or used[todo[3]]:
                    continue
                size = 4
        length, gain = total, credit
        for t in range(size):
            inc, bonus = flip(
                todo[t], E, lengths, prices, starts, cells, hit, used, dist, adj, deg
            )
            length += inc
            gain += bonus
        risk_length = bridge_cost(dist, adj, deg, tin, low, parent, progress, stack)
        if risk_length <= risk * length + 0.02:
            # A cheap bound precludes most expensive distance recomputations.
            temp = 2.45 * math.exp(-4.6 * turn / steps)
            cutoff = energy - temp * math.log(max(1.0e-18, np.random.random()))
            base = length - factor * gain + 0.09 * risk_length
            if base < cutoff + 8:
                stretch = average_trip(dist, unit, work)
                cost = (
                    base
                    + 58 * (stretch - goal)
                    + 1400 * max(0.0, stretch - goal) ** 1.3
                )
                if cost < cutoff:
                    energy = cost
                    total = length
                    credit = gain
                    if cost < bestscore:
                        bestscore = cost
                        best[:] = used
                    continue
        for t in range(size - 1, -1, -1):
            flip(todo[t], E, lengths, prices, starts, cells, hit, used, dist, adj, deg)
    return best, bestscore


def buckets(X, w):
    # Sort the population into 2 km tiles so a local route edit touches few cells.
    key = np.floor((X + 32) * 0.5).astype(int)
    code = key[:, 0] * 32 + key[:, 1]
    order = np.argsort(code, kind="stable")
    return (
        np.searchsorted(code[order], np.arange(1025)),
        X[order].copy(),
        w[order].copy(),
    )


@njit
def corridor(x1, y1, x2, y2, step, hit, offset, X, w):
    """Apply (+1), undo (-1) or preview (0) a segment; return marginal coverage."""
    vx = x2 - x1
    vy = y2 - y1
    scale = 1 / (vx * vx + vy * vy + 1e-24)
    total = 0.0
    p = 1 if step == -1 else 0
    for u in range(int(0.5 * (min(x1, x2) + 31)), int(0.5 * (max(x1, x2) + 33)) + 1):
        for v in range(
            int(0.5 * (min(y1, y2) + 31)), int(0.5 * (max(y1, y2) + 33)) + 1
        ):
            j = 32 * u + v
            for k in range(offset[j], offset[j + 1]):
                if step == 0 and hit[k]:
                    continue
                xx = X[k, 0] - x1
                yy = X[k, 1] - y1
                t = min(1.0, max(0.0, (xx * vx + yy * vy) * scale))
                xx -= t * vx
                yy -= t * vy
                # Small margin for a checker sampling the route every 50 m.
                if xx * xx + yy * yy < 0.9994**2:
                    if hit[k] == p:
                        total += w[k]
                    hit[k] += step
    return total


@njit
def footprint(V, E, offset, X, w):
    hit = np.zeros(len(X), np.int64)
    length = cover = 0.0
    for a, b in E:
        x, y = V[a]
        xx, yy = V[b]
        length += math.hypot(x - xx, y - yy)
        cover += corridor(x, y, xx, yy, 1, hit, offset, X, w)
    return hit, length, cover


def controls(P, edges, step):
    verts = list(P)
    links = []
    for a, b in edges:
        d = P[b] - P[a]
        n = max(1, int(0.65 + np.linalg.norm(d) / step))
        last = a
        for i in range(1, n):
            j = len(verts)
            verts.append(P[a] + (i / n) * d)
            links.append((last, j))
            last = j
        links.append((last, b))
    return np.array(verts), np.array(links, dtype=np.int64)


@njit
def shape(V, E, fixed, offset, X, w, seed, cycles, price, target, radius):
    # Move control points along the network. The terminals never move.
    np.random.seed(seed)
    if len(V) <= fixed:
        return V.copy()
    linked = np.full((len(V), 12), -1, np.int64)
    degree = np.zeros(len(V), np.int64)
    for a, b in E:
        if degree[a] < 12:
            linked[a, degree[a]] = b
        if degree[b] < 12:
            linked[b, degree[b]] = a
        degree[a] += 1
        degree[b] += 1
    hit, length, cover = footprint(V, E, offset, X, w)
    energy = length + price * max(target - cover, 0.0)
    opt = V.copy()
    low = energy
    for r in range(cycles):
        a = np.random.randint(fixed, len(V))
        if degree[a] < 1 or degree[a] > 12:
            continue
        at = r / cycles
        scale = radius * math.exp(-3.65 * at)
        heat = 0.075 * radius * math.exp(-6.5 * at)
        x, y = V[a]
        # Wide moves let a corridor find a parallel strip of population.
        dx = scale * np.random.randn()
        dy = scale * np.random.randn()
        if np.random.random() < 0.32:
            k = linked[a, np.random.randint(degree[a])]
            dx = V[k, 0] - x
            dy = V[k, 1] - y
            if np.random.random() < 0.76:
                if degree[a] == 2:
                    b = linked[a, 0] + linked[a, 1] - k
                    dx = 0.5 * (V[k, 0] + V[b, 0]) - x
                    dy = 0.5 * (V[k, 1] + V[b, 1]) - y
                f = np.random.random()
                dx *= f
                dy *= f
        xx = min(30.45, max(-30.45, x + dx))
        yy = min(30.45, max(-30.45, y + dy))
        nl, nc = length, cover
        for k in range(degree[a]):
            b = linked[a, k]
            u, v = V[b]
            nl += math.hypot(xx - u, yy - v) - math.hypot(x - u, y - v)
            nc -= corridor(x, y, u, v, -1, hit, offset, X, w)
            nc += corridor(xx, yy, u, v, 1, hit, offset, X, w)
        ne = nl + price * max(target - nc, 0.0)
        if ne <= energy or ne - energy < -heat * math.log(
            max(1e-16, np.random.random())
        ):
            V[a, 0], V[a, 1] = xx, yy
            energy, length, cover = ne, nl, nc
            if ne < low:
                low = ne
                opt[:] = V
        else:
            for k in range(degree[a]):
                b = linked[a, k]
                u, v = V[b]
                corridor(xx, yy, u, v, -1, hit, offset, X, w)
                corridor(x, y, u, v, 1, hit, offset, X, w)
    return opt


@njit
def feeders(V, E, offset, X, w, target):
    """Join uncovered population clusters with short feeder routes."""
    hit, _, covered = footprint(V, E, offset, X, w)
    limit = 350
    nv, ne = len(V), len(E)
    xy = np.empty((nv + 2 * limit, 2))
    pairs = np.empty((ne + 2 * limit, 2), dtype=np.int64)
    xy[:nv] = V
    pairs[:ne] = E
    dist = np.full(len(w), 1e7)
    px = np.zeros(len(w))
    py = np.zeros(len(w))
    edge = np.zeros(len(w), np.int64)
    pool = np.argsort(-w)
    for i in range(limit):
        if covered >= target:
            break
        best = 0.0
        chosen = -1
        start = 0
        mx = my = ex = ey = 0.0
        # Evaluate a selection of high-demand cells, refreshing the nearest
        # points only when a new line or a changed segment could be closer.
        for k in pool[: min(3400, len(w))]:
            if hit[k]:
                continue
            u, v = X[k]
            r = dist[k]
            for j in range(0 if r >= 1.0e6 else ne - 1, ne):
                a, b = pairs[j]
                x, y = xy[a]
                dx, dy = xy[b, 0] - x, xy[b, 1] - y
                h = min(
                    1.0,
                    max(
                        0.0,
                        ((u - x) * dx + (v - y) * dy) / (dx * dx + dy * dy + 1.0e-24),
                    ),
                )
                tx, ty = x + h * dx, y + h * dy
                z = (u - tx) ** 2 + (v - ty) ** 2
                if z < r:
                    r = z
                    px[k], py[k], edge[k] = tx, ty, j
            dist[k] = r
            d = math.sqrt(r)
            if d < 0.99:
                continue
            x, y = px[k], py[k]
            dirx, diry = (u - x) / d, (v - y) / d
            for back, side in (
                (0.996, 0.0),
                (0.86, 0.49),
                (0.86, -0.49),
                (0.53, 0.84),
                (0.53, -0.84),
                (0.27, 0.0),
            ):
                xx, yy = u - back * dirx + side * diry, v - back * diry - side * dirx
                if abs(xx) > 30.45 or abs(yy) > 30.45:
                    continue
                gain = corridor(x, y, xx, yy, 0, hit, offset, X, w)
                span = math.hypot(x - xx, y - yy)
                q = gain / (span + 0.06)
                if q > best:
                    best = q
                    chosen = edge[k]
                    mx, my, ex, ey = x, y, xx, yy
        if chosen < 0:
            break
        a, b = pairs[chosen]
        if math.hypot(mx - xy[a, 0], my - xy[a, 1]) < 1e-7:
            start = a
        elif math.hypot(mx - xy[b, 0], my - xy[b, 1]) < 1e-7:
            start = b
        else:
            start = nv
            xy[nv, 0], xy[nv, 1] = mx, my
            pairs[chosen, 1] = nv
            pairs[ne, 0], pairs[ne, 1] = nv, b
            ne += 1
            nv += 1
            for k in range(len(w)):
                if edge[k] == chosen:
                    dist[k] = 1.0e7
        xy[nv, 0], xy[nv, 1] = ex, ey
        pairs[ne, 0], pairs[ne, 1] = start, nv
        ne += 1
        nv += 1
        covered += corridor(mx, my, ex, ey, 1, hit, offset, X, w)
    return xy[:nv].copy(), pairs[:ne].copy()


def serialize(V, E, n):
    pts, edges = [], set()
    idx = {}
    for v in V:
        p = tuple(map(float, v))
        if p not in idx:
            idx[p] = len(pts)
            pts.append(p)
    ids = [idx[tuple(v)] for v in V]
    for a, b in E:
        a, b = ids[a], ids[b]
        if a != b:
            edges.add((min(a, b), max(a, b)))
    return {"nodes": pts, "links": sorted(edges), "peaks": ids[:n]}


def junctions(V, E, n):
    """Split crossings at a shared vertex. Preserve stops at the actual peaks."""
    segments = V[E]
    chosen = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1) > 0
    lines = node(MultiLineString(segments[chosen].tolist()))
    points = list(V[:n])
    num = {tuple(v): i for i, v in enumerate(points)}
    edges = set()
    for line in get_parts(lines):
        a = None
        for pos in line.coords:
            if pos not in num:
                num[pos] = len(points)
                points.append(pos)
            b = num[pos]
            if a is not None and a != b:
                edges.add((min(a, b), max(a, b)))
            a = b
    return np.asarray(points, dtype=float), np.array(sorted(edges), dtype=np.int64)


def travel(V, E, n):
    l = np.linalg.norm(V[E[:, 1]] - V[E[:, 0]], axis=1)
    A = csr_matrix((l, E.T), shape=(len(V), len(V)))
    return dijkstra(A, indices=np.arange(n), directed=False)


@njit
def strongest(V, D, unit, limit):
    """Try an express link. A shortest path uses it at most once, in either direction."""
    n = len(D)
    best, gain = 0.0, 0.0
    a = b = -1
    for u in range(len(V)):
        for v in range(u):
            span = math.hypot(V[u, 0] - V[v, 0], V[u, 1] - V[v, 1])
            if span < 0.001 or span > limit:
                continue
            # Ignore links already served by a reasonably direct route.
            redundant = False
            reach = 0
            for i in range(n):
                if D[i, u] + D[i, v] < span * 1.26:
                    redundant = True
                    break
                reach += abs(D[i, u] - D[i, v]) > span + 0.001
            if redundant or reach < 2:
                continue
            t = 0.0
            # Evaluate only pairs for which both endpoints would save distance.
            for i in range(n):
                if D[i, v] <= D[i, u] + span:
                    continue
                for j in range(n):
                    if D[j, u] <= D[j, v] + span:
                        continue
                    save = D[i, j] - D[i, u] - span - D[j, v]
                    if save > 0:
                        t += 2 * save * unit[i, j]
            value = t / (span + 0.065)
            if value > best:
                best, gain = value, t
                a, b = u, v
    return a, b, gain


def shortcut(V, E, n, unit, stretch):
    for _ in range(26):
        D = travel(V, E, n)
        value = (D[:, :n] * unit).sum()
        if value <= stretch:
            break
        a, b, improvement = strongest(V, D, unit, 11.0)
        if a < 0 or improvement <= 0.00002:
            break
        V, E = junctions(V, np.vstack((E, [a, b])), n)
    return V, E


def limits(P, X, w, dx, pop):
    """Set design margins from population, concentration and long gaps between peaks."""
    area = np.searchsorted(np.cumsum(-np.sort(-w)), 0.7) * dx
    # Long outskirts eat into the budget first. In a thin, lightly populated
    # catchment, short terminal branches use less material than an outer belt.
    from scipy.sparse.csgraph import minimum_spanning_tree

    line = minimum_spanning_tree(cdist(P, P))
    remoteness = np.clip(np.sum(np.maximum(line.data - 8.0, 0.0)) / 22.0, 0.0, 1.0)
    sparse = np.clip((5.25 - pop) / 2.4, 0.0, 1.0)
    size = np.clip((pop - 3.8) / 2.0, 0.0, 1.0)
    branch = 0.020 + 0.157 * remoteness * sparse
    stretch = 1.364 + 0.060 * sparse
    coverage = (
        0.693
        + 0.05 * size
        - 0.045 * sparse * remoteness * np.clip((area - 330) / 225.0, 0.0, 1.0)
    )
    return coverage, branch, stretch


def split_forks(V, E, weight):
    """Split an acute corner into a shared approach and two shorter arms."""
    neighbors = [[] for _ in V]
    for i, (a, b) in enumerate(E):
        neighbors[a].append((i, b))
        neighbors[b].append((i, a))
    # Create movable forks at busy stops. Tight angles give the largest saving.
    choices = []
    for a, arms in enumerate(neighbors):
        for k, (i, b) in enumerate(arms):
            for j, c in arms[:k]:
                u = V[b] - V[a]
                v = V[c] - V[a]
                r, s = np.linalg.norm(u), np.linalg.norm(v)
                if min(r, s) < 0.1:
                    continue
                t = u / r + v / s
                rate = np.linalg.norm(t)
                if rate > 1.32:
                    scale = min(r, s) * min(0.76, (rate - 1.0) * 0.73)
                    x = V[a] + scale * t / rate
                    saved = (
                        r
                        + s
                        - np.linalg.norm(x - V[c])
                        - np.linalg.norm(x - V[b])
                        - scale
                    )
                    if saved > weight * scale:
                        choices.append((-saved, a, b, c, i, j, x))
    used = set()
    points = list(V)
    links = [(a, b) for a, b in E]
    for _, a, b, c, i, j, x in sorted(choices, key=lambda t: t[0]):
        if i in used or j in used:
            continue
        p = len(points)
        points.append(x)
        links[i] = (p, b)
        links[j] = (p, c)
        links.append((p, a))
        used.update((i, j))
    return np.asarray(points), np.asarray(links, dtype=np.int64)


def recipe(
    P, X, w, dx, pop, options, spatial, trial, target, weight, stretch, branch, goal
):
    n = len(P)
    dense = -np.sort(-w)
    price = 0.5 * dx / dense[np.searchsorted(np.cumsum(dense), target - 0.095)]
    chosen, _ = tour(*options, 3702 + trial * 17, 460000, weight, stretch, branch)
    edges = options[0][chosen]
    v, e = controls(P, edges, 1.73)
    v = shape(v, e, n, *spatial, 9701 + trial, 175000, price, target, 0.58)
    v, e = junctions(v, e, n)
    if trial % 3 != 1:
        v, e = split_forks(v, e, 0.33)
    v, e = feeders(v, e, *spatial, target - 0.002)
    v = shape(v, e, n, *spatial, 1872 + trial, 150000, price * 1.6, target, 0.40)
    v, e = junctions(v, e, n)
    v, e = shortcut(v, e, n, options[3], goal + 0.007)
    v, e = feeders(v, e, *spatial, target)
    v = shape(v, e, n, *spatial, 2866 + trial, 95000, price * 2.4, target, 0.23)
    v, e = feeders(v, e, *spatial, target)
    v, e = junctions(v, e, n)
    v, e = shortcut(v, e, n, options[3], goal)
    return v, e


def design(d):
    P, X, w, dx = city_data(d)
    n = len(P)
    if n == 1:
        return {
            "nodes": [
                list(P[0]),
                [P[0, 0] + (0.05 if P[0, 0] < 0 else -0.05), P[0, 1]],
            ],
            "links": [(0, 1)],
            "peaks": [0],
        }
    if n < 4:
        return {
            "nodes": P.tolist(),
            "links": [(i, j) for j in range(n) for i in range(j)],
            "peaks": list(range(n)),
        }
    try:
        options = routes(P, X, w, dx)
    except QhullError:
        # Collinear terminals cannot be triangulated. Join the stops in order.
        axis = int(np.argmax(np.ptp(P, axis=0)))
        perm = np.argsort(P[:, axis], kind="stable").tolist()
        return {
            "nodes": P.tolist(),
            "links": list(itertools.pairwise(perm)),
            "peaks": list(range(n)),
        }
    spatial = buckets(X, w)
    pop = sum(q[2] for q in d["people"]) * 1.0e-6
    target, branch, goal = limits(P, X, w, dx, pop)
    best = None
    best_length = np.inf
    for trial, (weight, stretch) in enumerate(
        (
            (0.86, 1.30),
            (1.12, 1.327),
            (0.69, 1.36),
            (1.06, 1.385),
            (0.78, 1.303),
            (0.97, 1.348),
        )
    ):
        v, e = recipe(
            P,
            X,
            w,
            dx,
            pop,
            options,
            spatial,
            trial,
            target,
            weight,
            stretch,
            branch,
            goal,
        )
        _, length, cover = footprint(v, e, *spatial)
        detour = (travel(v, e, n)[:, :n] * options[3]).sum()
        score = length + 3000 * max(0.0, target - cover) + 850 * max(0.0, detour - goal)
        if score < best_length:
            best_length = score
            best = serialize(v, e, n)
    return best


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as source:
        result = design(json.load(source))
    with open(sys.argv[2], "w", encoding="utf-8") as out:
        json.dump(result, out, separators=(",", ":"))

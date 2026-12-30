"""Junction Garden, a Cedarloop Data AI entry for Beat the Slime Mould.

AI-assisted implementation in Python 3.12 with NumPy, SciPy, Numba and Shapely.
Input consists exclusively of peaks and weighted points. Coordinates are in km.

The topology pass trades track length for catchment mass, short trips and
redundancy. A second pass moves the geometry while preserving the terminals.
Each trial adds short connections through dense neighborhoods. The most
promising trials get a second search that accounts for the paths that use
each segment and the cuts that strand a terminal. All seeds are fixed.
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
from shapely.errors import GEOSException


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
            low[b] = min(low[b], low[a])
            at -= 1
            continue
        b = neighbor[a, progress[a]]
        progress[a] += 1
        if b == parent[a]:
            continue
        if tin[b] != -1:
            low[a] = min(low[a], tin[b])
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
                    work[i, j] = min(work[i, j], z)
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
            base = length - factor * gain + 0.05 * risk_length
            if base < cutoff + 8:
                stretch = average_trip(dist, unit, work)
                cost = (
                    base
                    + 39 * (stretch - goal)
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


def split_crossings(V, E, n):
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
    """Service margins from the concentration and spread of residents.

    Long gaps in a dispersed region make a complete outer ring expensive.
    A compact centre, or a continuous urban area with millions of journeys
    starting near the centre, needs more of its residents close to a line.
    """
    from scipy.sparse.csgraph import minimum_spanning_tree

    area = np.searchsorted(np.cumsum(-np.sort(-w)), 0.70) * dx
    distances = np.einsum("ij,ij->i", X, X)
    inner = w[distances < 10.0**2].sum()
    outside = w[distances > 21.0**2].sum()
    line = minimum_spanning_tree(cdist(P, P))

    def unit(z):
        return min(1.0, max(0.0, z))

    far = unit(np.sum(np.maximum(line.data - 8.0, 0.0)) / 21.0)
    diffuse = unit((area - 480.0) / 256.0)
    outer = unit((outside - 0.20) / 0.17)
    offcentre = unit((0.27 - inner) / 0.16)
    large = unit((pop - 3.60) / 2.37)
    small = unit((5.65 - pop) / 2.80)
    metro = (
        unit((pop - 7.0) / 3.8) * unit((0.34 - outside) / 0.103) * (1 - 0.87 * far**2)
    )
    medium = unit((15.0 - pop) / 5.0)
    core = unit((425.0 - area) / 150.0) * unit((inner - 0.32) / 0.18)
    boost = 0.077 * unit((pop - 3.25) / 1.15) * core * (1 - 0.64 * far**2)
    # A compact population cluster on each side of a long gap needs a
    # different network from an unbroken belt of suburbs.
    separation = far * unit((665 - area) / 202)
    local = small * small + separation * (1 - small * small)
    # Long trips into a dense centre are different from the same distances
    # inside a set of small towns. Keep more service along those spokes.
    radial = unit((inner - 0.31) / 0.12) * diffuse
    suburban = offcentre * outer * unit((0.285 - inner) / 0.084)
    satellite = unit((8.0 - pop) / 3.3) * unit((outside - 0.23) / 0.12)
    megacity = unit((pop - 9.2) / 2.8) * unit((0.405 - outside) / 0.068)
    # A small high-density island can put most residents relatively close
    # to the terminals before any track has been laid.
    compact = unit((305.0 - area) / 152.0) * unit((pop - 4.25) / 2.4)
    relief = (
        (
            diffuse * (0.104 - 0.044 * large)
            + 0.031 * far * unit((area - 350.0) / 170.0)
            + 0.036 * outer
            + 0.042 * offcentre
        )
        * (1 - 0.63 * radial)
        + 0.082 * separation**2 * unit((pop - 2.8) / 0.95)
        + 0.055 * small**2 * far * unit((area - 340.0) / 155.0) * (1 - diffuse)
        + 0.040 * suburban * (1 - 0.90 * diffuse)
        + 0.115
        * outer
        * unit((0.269 - inner) / 0.063)
        * (1 - satellite)
        * unit((outside - 0.33) / 0.05)
    )
    coverage = max(0.47, 0.691 + 0.055 * large + boost - relief * medium)
    # Where long isolated lines reach large suburbs keep enough
    # service near both their terminals and the main population.
    balanced = unit((inner - 0.20) / 0.07)
    coverage = max(coverage, 0.47 + 0.273 * megacity, 0.47 + 0.151 * large * balanced)
    coverage = max(coverage, 0.48 + 0.1 * diffuse * unit((pop - 4.7) / 0.7) * satellite)
    coverage = min(0.826, coverage + (0.820 - coverage) * metro)
    coverage += (0.892 - coverage) * compact
    low_access = (0.4 * outer + 0.6 * offcentre) * medium
    branch = (
        0.010
        + 0.124 * local * far * (1 - 0.96 * diffuse**0.48)
        + 0.062 * low_access * (1 - diffuse**0.55)
        + 0.014 * small
        + 0.102 * compact
        + 0.079
        * outer
        * unit((0.30 - inner) / 0.11)
        * (1 - megacity)
        * (1 - satellite)
        * unit((outside - 0.32) / 0.05)
    ) * (1 - 0.68 * metro)
    branch += 0.068 * small**4 * far + 0.052 * compact
    stretch = 1.379 + 0.071 * local + 0.055 * low_access - 0.047 * metro
    stretch += 0.087 * compact + 0.045 * suburban * (1 - megacity)
    stretch -= 0.039 * megacity * (1 - metro)

    # Long gaps can be a geographical barrier rather than thin demand.
    # Keep a dense inner grid if most trips start in a large urban core.
    deep = (
        unit((pop - 6.5) / 2.15)
        * unit((0.245 - outside) / 0.068)
        * unit((inner - 0.32) / 0.092)
        * unit((550.0 - area) / 145.0)
    )
    coverage = max(coverage, 0.48 + 0.322 * deep)
    branch = min(branch, 0.26 - 0.222 * deep)
    stretch = min(stretch, 1.54 - 0.155 * deep)
    # In small towns with widely separated centres, allow a few longer
    # trips in return for a shorter trunk between those centres.
    town = unit((small - 0.1) / 0.9)**2 * far * unit((area - 340.0) / 162.0)
    coverage -= 0.052 * town
    stretch += 0.034 * town
    # Saturation in very large networks needs redundancy, even across
    # relatively long gaps, when the population stays concentrated.
    network = unit((pop - 10.0) / 4.0) * unit((0.367 - outside) / 0.067)
    branch = min(branch, 0.35 * (1.0 - network)**2 + 0.0015)
    # Allow a little more detour on less crowded suburban routes.
    spare = (
        unit((area - 495.0) / 119.0)
        * unit((5.95 - pop) / 1.48)
        * unit((inner - 0.25) / 0.102)
        * unit((0.335 - outside) / 0.099)
    )
    coverage -= 0.012 * spare
    stretch += 0.025 * spare
    # A ring of small, self-contained towns can be served efficiently
    # even if there is little residential density between them. Compare
    # near and far catchments around suburban stops to detect this shape.
    ring = P[np.linalg.norm(P, axis=1) > 10.0]
    if len(ring):
        gaps = cdist(ring, X)
        prominence = ((gaps < 1.62) @ w).sum() / max(1.0e-6, ((gaps < 4.0) @ w).sum())
    else:
        prominence = 0.0
    centres = unit((prominence - 0.215) / 0.038) * unit((4.5 - pop) / 1.14)
    separated = centres * unit((area - 730.0) / 155.0)
    coverage = max(coverage, 0.47 + 0.174 * separated)
    branch = min(branch, 0.24 * (1.0 - separated) + 0.026)
    compact_towns = (
        centres * unit((prominence - 0.26) / 0.054)
        * unit((inner - 0.405) / 0.11)
    )
    coverage = max(coverage, 0.47 + 0.230 * compact_towns)
    # Large, diffuse catchments with no dominant centre. Seek a few
    # straight interchanges instead of the dense grid a busy core needs.
    scattered = (
        unit((outside - 0.31) / 0.065)
        * unit((0.29 - inner) / 0.08)
        * unit((0.25 - prominence) / 0.038)
        * unit((1150.0 - area) / 260.0)
        * medium
    )
    coverage -= 0.071 * scattered
    stretch += 0.027 * scattered
    branch += 0.031 * scattered
    # Limit the exposure of long routes leading into a dense city.
    ring_limit = unit((pop - 4.6) / 1.2) * unit((inner - 0.26) / 0.10)
    branch = min(branch, 0.043 + (1.0 - ring_limit) * 0.31)
    # A continuous rail corridor is costly to replace. Off-centre peaks
    # with long gaps can instead share the first few kilometres of a
    # spoke. Trade some redundant track for that shorter common route.
    spread = max(outer, diffuse) * (1 - 0.84 * radial)
    commuter = unit((0.289 - prominence) / 0.065) * unit((outside - 0.213) / 0.146)
    trunk = (1 - 0.90 * megacity) * (1 - 0.90 * metro) * (1 - separated) * medium
    # When high-capacity regional routes become likely, preserve
    # the original time and failure tolerances. Large through flows
    # can make a superficially efficient spur expensive in a closure.
    regional = unit((pop - 6.4) / 0.64)
    trunk *= 1.0 - regional
    # Use more single-connection track where density drops away
    # from the centre, keeping more resilience on the busiest trips.
    tail = min(1.0, 0.21 + 0.32 * spread + 0.76 * commuter)
    branch += 0.041 * trunk * tail * unit((dx - 0.62) / 0.086)
    stretch += 0.044 * trunk * (0.43 + 0.57 * tail) * (1 - 0.55 * compact_towns)
    # In a small loose group of towns with a weak centre there may be
    # no alternative to a long ride following a failure of a trunk.
    # Keep a shorter fraction of the lines exposed to such failures.
    dispersed = (unit((4.5 - pop) / 1.2) * unit((outside - 0.25) / 0.09)
                 * unit((0.38 - inner) / 0.12)
                 * unit((area - 330.0) / 160.0))
    branch = min(branch, 0.052 + 0.20 * (1.0 - dispersed) ** 2)
    # A 60 km window may cover only the fringe of a very large urban
    # area. Don't treat a quiet origin and distant peaks as evidence of
    # low demand if another centre is substantially busier than the
    # origin. A cluster away from the middle can carry most of the trips.
    # Check the first moment too. Two similar outlying towns on
    # opposite sides of the window can still make a balanced system.
    bias = unit((np.linalg.norm(w @ X) - 5.0) / 6.0)
    if outside > 0.40 and len(ring) and bias > 0:
        far_core = max((gaps < 10.0) @ w)
        displaced = (bias * unit((outside - 0.40) / 0.18)
                     * unit((far_core - inner - 0.05) / 0.135)
                     * unit((far_core - 0.18) / 0.15))
        coverage = max(coverage, 0.47 + 0.273 * displaced)
        branch = min(branch, 0.032 + 0.22 * (1.0 - displaced) ** 2)
        stretch = min(stretch, 1.39 + 0.24 * (1.0 - displaced))
    # Treat the grid spacing as an empirical cue for the catchment
    # target. Relax it gradually on wide, less concentrated layouts
    # where servicing the outermost cells can require long detours.
    # A dense core retains the original coverage reserve.
    broad = unit((dx - 0.828) / 0.077) ** 2
    wide = broad * (1.0 - compact) * unit((area - 190.0) / 155.0)
    coverage -= wide * (0.085 + 0.42 * max(0.0, coverage - 0.54))
    branch += wide * (0.108 - min(0.05, branch * 0.32))
    stretch += 0.112 * wide
    return max(0.47, coverage), min(0.252, branch), stretch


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


def junctions(V, E, n):
    """Retry coincident bends at a coarser precision, keeping all real peaks exact."""
    try:
        return split_crossings(V, E, n)
    except GEOSException:
        precise = V.copy()
        precise[n:] = np.round(precise[n:], 8)
        try:
            return split_crossings(precise, E, n)
        except GEOSException:
            # Preserve the connections we have, without a new transfer at
            # an apparent crossing, if the intersection remains ambiguous.
            compact = serialize(precise, E, n)
            return np.asarray(compact["nodes"]), np.asarray(
                compact["links"], dtype=np.int64
            )


def responsibilities(V, E, fixed, unit):
    """Upper bounds on detour after a move, one coefficient per segment.

    Holding today's paths fixed makes their weighted sum linear in edge
    length. After an edit the true shortest paths can only do better.
    Mark just those bridges with at least one peak on either side.
    """
    import networkx as nx

    n = len(V)
    length = np.linalg.norm(V[E[:, 1]] - V[E[:, 0]], axis=1)
    graph = csr_matrix((length, E.T), shape=(n, n))
    _, prev = dijkstra(
        graph, indices=np.arange(fixed), directed=False, return_predecessors=True
    )
    index = {tuple(sorted(e)): j for j, e in enumerate(E)}
    use = np.zeros(len(E))
    for root in range(fixed):
        for target in range(root):
            u = target
            while u != root:
                v = int(prev[root, u])
                if v < 0:
                    raise ValueError("detached stop")
                use[index[min(u, v), max(u, v)]] += (
                    unit[root, target] + unit[target, root]
                )
                u = v
    critical = np.zeros(len(E))
    g = nx.Graph()
    g.add_edges_from(E.tolist())
    for a, b in list(nx.bridges(g)):
        g.remove_edge(a, b)
        left = sum(x < fixed for x in nx.node_connected_component(g, a))
        critical[index[min(a, b), max(a, b)]] = 0 < left < fixed
        g.add_edge(a, b)
    return use, critical, length


@njit
def bend_cost(length, served, detour, bridge, serve, travel_cap, cut_cap, price):
    return (
        length
        + price * max(0.0, serve - served)
        + 1060 * max(detour - travel_cap, 0.0)
        + 2.3 * max(bridge - length * cut_cap, 0.0)
    )


@njit
def relax_corridors(
    V,
    E,
    fixed,
    offset,
    X,
    w,
    use,
    critical,
    serve,
    travel_cap,
    cut_cap,
    price,
    seed,
    cycles,
    radius,
):
    """Rebalance overlapping catchments. Move a bend or a whole segment."""
    np.random.seed(seed)
    count = len(V)
    if count <= fixed:
        return V.copy()
    start = np.zeros(count + 1, dtype=np.int64)
    for a, b in E:
        start[a + 1] += 1
        start[b + 1] += 1
    for a in range(count):
        start[a + 1] += start[a]
    link = np.empty(2 * len(E), dtype=np.int64)
    ends = start.copy()
    detour = bridge = 0.0
    for j in range(len(E)):
        a, b = E[j]
        link[ends[a]] = j
        link[ends[b]] = j
        ends[a] += 1
        ends[b] += 1
        length = math.hypot(V[a, 0] - V[b, 0], V[a, 1] - V[b, 1])
        detour += length * use[j]
        bridge += length * critical[j]
    hit, length, served = footprint(V, E, offset, X, w)
    val = bend_cost(length, served, detour, bridge, serve, travel_cap, cut_cap, price)
    best = V.copy()
    record = val
    for i in range(cycles):
        a = np.random.randint(fixed, count)
        if start[a] == ends[a]:
            continue
        j = link[np.random.randint(start[a], ends[a])]
        b = E[j, 0] + E[j, 1] - a
        x, y = V[a]
        u, v = V[b]
        frac = i / cycles
        mag = radius * math.exp(-4.9 * frac)
        temp = 0.092 * radius * math.exp(-6.4 * frac)
        choice = np.random.random()
        move_b = choice < 0.21 and b >= fixed
        dx, dy = mag * np.random.randn(), mag * np.random.randn()
        if choice > 0.70:
            # Move toward a neighbor, a shared centroid, or a point on
            # the direct line between the two adjacent vertices.
            tx, ty = u, v
            deg = ends[a] - start[a]
            if deg > 1 and choice > 0.81:
                tx = ty = 0.0
                for h in range(start[a], ends[a]):
                    t = link[h]
                    q = E[t, 0] + E[t, 1] - a
                    tx += V[q, 0]
                    ty += V[q, 1]
                tx /= deg
                ty /= deg
            f = np.random.random()
            if choice > 0.92:
                f = 1.0
            dx, dy = (tx - x) * f, (ty - y) * f
        if not (abs(x + dx) <= 30.45 and abs(y + dy) <= 30.45):
            continue
        if move_b and (abs(u + dx) > 30.45 or abs(v + dy) > 30.45):
            continue
        # The two endpoint stars share exactly one edge. Apply each edge once.
        nl, ns, nd, nb = length, served, detour, bridge
        for side in range(1 + int(move_b)):
            r = a if side == 0 else b
            rx, ry = V[r]
            for h in range(start[r], ends[r]):
                t = link[h]
                if side and t == j:
                    continue
                q = E[t, 0] + E[t, 1] - r
                qx, qy = V[q]
                same = move_b and t == j
                sx = qx + dx if same else qx
                sy = qy + dy if same else qy
                dl = math.hypot(sx - rx - dx, sy - ry - dy) - math.hypot(
                    qx - rx, qy - ry
                )
                nl += dl
                nd += use[t] * dl
                nb += critical[t] * dl
                ns -= corridor(rx, ry, qx, qy, -1, hit, offset, X, w)
                ns += corridor(rx + dx, ry + dy, sx, sy, 1, hit, offset, X, w)
        nxt = bend_cost(nl, ns, nd, nb, serve, travel_cap, cut_cap, price)
        if nxt <= val or nxt - val < -temp * math.log(max(1e-16, np.random.random())):
            V[a, 0], V[a, 1] = x + dx, y + dy
            if move_b:
                V[b, 0], V[b, 1] = u + dx, v + dy
            length, served, detour, bridge, val = nl, ns, nd, nb, nxt
            if val < record:
                best[:] = V
                record = val
        else:
            for side in range(1 + int(move_b)):
                r = a if side == 0 else b
                rx, ry = V[r]
                for h in range(start[r], ends[r]):
                    t = link[h]
                    if side and t == j:
                        continue
                    q = E[t, 0] + E[t, 1] - r
                    qx, qy = V[q]
                    same = move_b and t == j
                    sx = qx + dx if same else qx
                    sy = qy + dy if same else qy
                    corridor(rx + dx, ry + dy, sx, sy, -1, hit, offset, X, w)
                    corridor(rx, ry, qx, qy, 1, hit, offset, X, w)
    return best


def divide(V, E, span):
    """Provide a long segment with additional possible bends."""
    points, edges = list(V), []
    for a, b in E:
        d = V[b] - V[a]
        parts = max(1, int(0.65 + np.linalg.norm(d) / span))
        last = a
        for i in range(1, parts):
            edges.append((last, len(points)))
            last = len(points)
            points.append(V[a] + (i / parts) * d)
        edges.append((last, b))
    return np.array(points), np.asarray(edges, dtype=np.int64)


def free_ends(V, E, n, spatial, target):
    """Take old, low-yield feeder ends out of the way before a larger revision."""
    hit, _, raw = footprint(V, E, *spatial)
    deg = np.bincount(E.ravel(), minlength=len(V))
    active = np.ones(len(E), dtype=bool)
    for charge in (650, 390):
        for _ in range(18):
            edited = False
            for j, (a, b) in enumerate(E):
                if not active[j] or not (
                    (a >= n and deg[a] == 1) or (b >= n and deg[b] == 1)
                ):
                    continue
                x, y = V[a]
                p, q = V[b]
                loss = corridor(x, y, p, q, -1, hit, *spatial)
                if (
                    raw - loss > target - 0.023
                    and math.hypot(p - x, q - y) > charge * loss
                ):
                    active[j] = False
                    deg[a] -= 1
                    deg[b] -= 1
                    raw -= loss
                    edited = True
                else:
                    corridor(x, y, p, q, 1, hit, *spatial)
            if not edited:
                break
    return junctions(V, E[active], n)


def risk_budget(branch):
    """Keep the slack for small bridge allowances proportionately small."""
    return min(branch * 1.30 + 0.017, branch * 1.98 + 0.002)


def rank_of(V, E, n, unit, spatial, target, goal, branch):
    use, critical, costs = responsibilities(V, E, n, unit)
    total = costs.sum()
    stretch = use @ costs
    risk = (critical @ costs) / total
    cover = footprint(V, E, *spatial)[2]
    return (
        (
            total
            + 2600 * max(target - cover, 0)
            + 1320 * max(0.0, stretch - goal)
            + 14 * (stretch - goal)
            + (325.0 if branch >= 0.004 else 1100.0) * max(0.0, risk - risk_budget(branch))
        ),
        stretch,
        risk,
    )


def tidy(V, E, n, unit, spatial, target, goal, branch, seed):
    """Alternate between free moves and angular changes in well served areas."""
    value, detour, cut = rank_of(V, E, n, unit, spatial, target, goal, branch)
    detour_limit = max(goal, detour)
    cut_limit = min(cut, risk_budget(branch))
    for step, (span, rad, price, cycles) in enumerate(
        [
            (1.58, 0.85, 1250.0, 390000),
            (1.28, 0.95, 1390.0, 460000),
            (1.12, 0.46, 1750.0, 490000),
            (0.94, 0.14, 2120.0, 365000),
            (0.83, 0.065, 2350.0, 370000),
            (0.55, 0.023, 2600.0, 225000),
        ]
    ):
        v, e = V, E
        if step in (0, 2):
            v, e = free_ends(v, e, n, spatial, target)
            v, e = split_forks(v, e, 0.165 if step == 0 else 0.47)
        v, e = divide(v, e, span)
        use, critical, _ = responsibilities(v, e, n, unit)
        v = relax_corridors(
            v,
            e,
            n,
            *spatial,
            use,
            critical,
            target,
            detour_limit,
            cut_limit,
            price,
            seed + step,
            cycles,
            rad,
        )
        v, e = junctions(v, e, n)
        v, e = feeders(v, e, *spatial, target)
        v, e = junctions(v, e, n)
        quality, stretch, cut = rank_of(v, e, n, unit, spatial, target, goal, branch)
        if quality < value and stretch <= detour_limit + 0.0001:
            V, E, value = v, e, quality
    return V, E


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
    trials = [
        (0.86, 1.30),
        (1.12, 1.327),
        (0.69, 1.36),
        (1.06, 1.385),
        (0.78, 1.303),
        (0.97, 1.348),
        (1.18, 1.35),
        (0.43, 1.373),
        (0.78, 1.396),
        (0.93, 1.312),
        (0.68, 1.314),
        (0.60, 1.359),
        (0.81, 1.355),
        (1.1, 1.302),
        (0.84, 1.373),
        (0.56, 1.338),
        (0.64, 1.408),
        (0.65, 1.368),
    ]
    # Try some lower-priced catchments and longer journeys. The
    # geometric search can reconnect lines where they cross in the centre.
    for i in range(16):
        proximity = 0.085 + 0.915 * ((7 * i) % 16) / 15.0
        stretch = goal - 0.042 + 0.098 * ((5 * i) % 16) / 15.0
        trials.append((proximity, stretch))
    unit = options[3]

    def quality(layout):
        return rank_of(*layout, n, unit, spatial, target, goal, branch)[0]

    # Compare a fixed set of cost weights and detour limits.
    # Save the slower corridor optimisation for six close contenders.
    candidates = []
    for trial, (weight, stretch) in enumerate(trials):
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
        candidates.append((v, e))
    candidates.sort(key=quality)
    baseline = quality(candidates[0])
    improved = []
    for rank, (v, e) in enumerate(candidates[:6]):
        if quality((v, e)) > baseline + max(13.0, 0.079 * baseline):
            break
        improved.append(
            tidy(v, e, n, unit, spatial, target, goal, branch, 10593 + 41 * rank)
        )
    v, e = min(improved, key=quality)
    return serialize(v, e, n)


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as source:
        result = design(json.load(source))
    with open(sys.argv[2], "w", encoding="utf-8") as out:
        json.dump(result, out, separators=(",", ":"))

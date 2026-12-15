import heapq
import math
import numpy as np

N8 = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def astar(occ, start, goal):
    """occ[iy, ix] bool. start/goal = (ix, iy). Returns list of cells or None."""
    ny, nx = occ.shape
    start, goal = tuple(start), tuple(goal)
    h = lambda c: math.hypot(c[0] - goal[0], c[1] - goal[1])
    g, came, open_ = {start: 0.0}, {}, [(h(start), start)]
    while open_:
        _, cur = heapq.heappop(open_)
        if cur == goal:
            path = [cur]
            while cur in came:
                cur = came[cur]
                path.append(cur)
            return path[::-1]
        for dx, dy in N8:
            n = (cur[0] + dx, cur[1] + dy)
            if not (0 <= n[0] < nx and 0 <= n[1] < ny) or occ[n[1], n[0]]:
                continue
            if dx and dy and (occ[cur[1], n[0]] or occ[n[1], cur[0]]):   # no corner cutting
                continue
            ng = g[cur] + (1.4142 if dx and dy else 1.0)
            if ng < g.get(n, 1e18):
                g[n], came[n] = ng, cur
                heapq.heappush(open_, (ng + h(n), n))
    return None


def visible(occ, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = int(np.ceil(np.hypot(*(b - a)) * 2)) + 1
    for t in np.linspace(0, 1, n):
        x, y = np.round(a + t * (b - a)).astype(int)
        if occ[y, x]:
            return False
    return True


def simplify(occ, cells):
    out, i = [cells[0]], 0
    while i < len(cells) - 1:
        j = len(cells) - 1
        while j > i + 1 and not visible(occ, cells[i], cells[j]):
            j -= 1
        out.append(cells[j])
        i = j
    return out


def resample(pts, step):
    pts = np.asarray(pts, float)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    q = np.linspace(0, s[-1], max(2, int(s[-1] / step) + 1))
    return np.column_stack([np.interp(q, s, pts[:, 0]), np.interp(q, s, pts[:, 1])])


def smooth(occ, pts, iters, to_cell, wd=0.1, ws=0.4):
    """Classic data/smoothness gradient smoothing; a point stays put if it would enter an obstacle."""
    p, orig = pts.copy(), pts.copy()
    for _ in range(iters):
        for i in range(1, len(p) - 1):
            new = p[i] + wd * (orig[i] - p[i]) + ws * (p[i - 1] + p[i + 1] - 2 * p[i])
            c = to_cell(new)
            if not occ[c[1], c[0]]:
                p[i] = new
    return p


def plan(omap, raw, inflated, start_xy, goal_xy, radius, pc):
    """raw/inflated = this robot's occupancy (omap.occupancy). Floor coords in, Nx2 path out (or None)."""
    occ = inflated.copy()
    s, g = omap.to_cell(start_xy), omap.to_cell(goal_xy)
    if not (omap.inside(s) and omap.inside(g)) or raw[g[1], g[0]]:
        return None
    # robot may sit inside the inflation band: let it leave through non-raw cells near the start
    r = int(np.ceil(radius / omap.cell)) + 2
    ys, xs = slice(max(0, s[1] - r), s[1] + r + 1), slice(max(0, s[0] - r), s[0] + r + 1)
    occ[ys, xs] = raw[ys, xs]
    # the cells under the robot are free by definition (it is standing there): lets it drive out even when
    # it ended up inside a blocked zone (e.g. a box slot it swung into)
    k = int(np.ceil(radius / omap.cell))
    occ[max(0, s[1] - k):s[1] + k + 1, max(0, s[0] - k):s[0] + k + 1] = False
    occ[g[1], g[0]] = False
    cells = astar(occ, s, g)
    if cells is None:
        return None
    pts = omap.to_xy(simplify(occ, cells))
    pts[0], pts[-1] = start_xy, goal_xy
    return smooth(occ, resample(pts, pc['resample_m']), pc['smooth_iters'], omap.to_cell)


if __name__ == '__main__':
    occ = np.zeros((20, 30), bool)
    occ[0:15, 15] = True                                 # wall with a gap at the top
    path = astar(occ, (2, 2), (27, 2))
    assert path[0] == (2, 2) and path[-1] == (27, 2)
    assert all(not occ[y, x] for x, y in path) and max(y for _, y in path) >= 15
    simp = simplify(occ, path)
    assert all(visible(occ, a, b) for a, b in zip(simp, simp[1:])) and len(simp) < len(path)
    occ[:, 20] = True
    assert astar(occ, (2, 2), (27, 2)) is None
    print('planner ok', len(path), '->', len(simp))

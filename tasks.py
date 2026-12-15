"""Items on the floor -> robot assignment -> a goal in front of each item.
Items are blobs of the depth obstacle map (robots are already masked out of omap.raw)."""
import itertools
import math

import cv2
import numpy as np


def find_items(omap, area, min_cells):
    """-> [(cx, cy, radius_m)] blobs inside area = [xmin, xmax, ymin, ymax], largest first."""
    raw = cv2.morphologyEx(omap.raw.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))  # one pile = one blob
    n, lab, stats, cent = cv2.connectedComponentsWithStats(raw, connectivity=8)
    items = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_cells:
            continue
        cx, cy = omap.to_xy(cent[i])
        if not (area[0] <= cx <= area[1] and area[2] <= cy <= area[3]):
            continue
        ys, xs = np.nonzero(lab == i)
        r = float(np.max(np.hypot(*(omap.to_xy(np.column_stack([xs, ys])) - (cx, cy)).T))) + omap.cell / 2
        items.append((float(cx), float(cy), r, int(stats[i, cv2.CC_STAT_AREA])))
    items.sort(key=lambda it: -it[3])
    return [it[:3] for it in items]


def vivid_mask(img, sat_min, dark_max, bright_min):
    """Pixels that can't be the wood floor: much more saturated (colored paper, caps), much darker (black
    paper) or much brighter (white paper). Measured floor here: S <= 36, V 80-148."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s, v = hsv[..., 1], hsv[..., 2]
    return (((s >= sat_min) & (v >= 40)) | (v <= dark_max) | (v >= bright_min)).astype(np.float32)


def find_color_items(mask, cal, area, robot_masks, min_px):
    """Small flat things depth can't see (pen caps ~1 cm tall). mask = vivid pixels (already averaged over
    frames by the caller, then thresholded). -> [(x, y, r)] on the floor plane."""
    n, _, st, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < min_px:
            continue
        x, y = cal.pix2floor([cent[i]])[0]
        if not (area[0] <= x <= area[1] and area[2] <= y <= area[3]):
            continue
        if any(math.dist((x, y), (mx, my)) < mr for mx, my, mr in robot_masks):
            continue                                 # robot bodies have colored parts (wheels, boards)
        # footprint radius from the pixel extent, at least one map cell
        w = max(st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT])
        r = max(0.05, float(np.linalg.norm(cal.pix2floor([cent[i] + (w / 2, 0)])[0] - (x, y))))
        out.append((float(x), float(y), r))
    return out


def free_near(p, inflated, omap, max_r=0.6):
    """p itself if free, else the closest free point on rings around it."""
    for rad in np.arange(0, max_r + 1e-9, omap.cell):
        for a in np.linspace(0, 2 * math.pi, max(1, int(rad / omap.cell) * 8), endpoint=False):
            q = (p[0] + rad * math.cos(a), p[1] + rad * math.sin(a))
            c = omap.to_cell(q)
            if omap.inside(c) and not inflated[c[1], c[0]]:
                return q
    return None


def assign_random(robot_xy, items, rng):
    """Baseline for comparison: pair free robots and queued items at random (no travel time at all)."""
    names, idx = list(robot_xy), list(range(len(items)))
    rng.shuffle(names)
    rng.shuffle(idx)
    return dict(zip(names, idx))


def assign(robot_xy, items, cost=None):
    """Min total cost matching (exhaustive = optimal, fine for a handful). robot_xy: {name: (x, y)} -> {name: item index}.
    cost(name, item) defaults to straight-line distance."""
    cost = cost or (lambda name, it: math.dist(robot_xy[name], it[:2]))
    names = list(robot_xy)
    k = min(len(names), len(items))
    C = {(r, i): cost(r, items[i]) for r in names for i in range(len(items))}
    best, best_cost = {}, float('inf')
    for rs in itertools.permutations(names, k):
        for its in itertools.permutations(range(len(items)), k):
            cost_sum = sum(C[r, i] for r, i in zip(rs, its))
            if cost_sum < best_cost:
                best, best_cost = dict(zip(rs, its)), cost_sum
    return best


def standoff(item, robot_xy, inflated, omap, robot_radius, gap, avoid=(), avoid_r=0.0):
    """Free point on a ring around the item, closest to the robot (= the item's near side).
    avoid: spots the robot must not park on while loading (other slots: parking there blocked the robot
    heading for that slot -> two robots waited for each other forever in simulation)."""
    cx, cy, r = item
    R = r + robot_radius + gap
    best = None
    for a in np.linspace(0, 2 * math.pi, 48, endpoint=False):
        p = (cx + R * math.cos(a), cy + R * math.sin(a))
        c = omap.to_cell(p)
        if not omap.inside(c) or inflated[c[1], c[0]]:
            continue
        if any(math.dist(p, s) < avoid_r and math.dist(s, (cx, cy)) > 0.05 for s in avoid):
            continue
        d = math.dist(p, robot_xy)
        if best is None or d < best[0]:
            best = (d, p)
    return None if best is None else best[1]


if __name__ == '__main__':
    class Grid:                                       # minimal stand-in for ObstacleMap
        cell, x0, y0, nx, ny = 0.05, 0.0, 0.0, 60, 40

        def to_xy(self, c):
            return (np.asarray(c, float) + 0.5) * self.cell + (self.x0, self.y0)

        def to_cell(self, xy):
            return np.floor((np.asarray(xy, float) - (self.x0, self.y0)) / self.cell).astype(int)

        def inside(self, c):
            return 0 <= c[0] < self.nx and 0 <= c[1] < self.ny

    g = Grid()
    g.raw = np.zeros((40, 60), bool)
    g.raw[5:9, 10:14] = True          # item A ~ (0.6, 0.35)
    g.raw[5:9, 40:44] = True          # item B ~ (2.1, 0.35)
    g.raw[30, 30] = True              # speck: too small
    g.raw[20:24, 57:60] = True        # outside the area
    items = find_items(g, [0, 2.6, 0, 2], 4)
    assert len(items) == 2, items
    a = assign({'R1': (2.2, 1.5), 'R2': (0.5, 1.5), 'R3': (1.3, 1.9)}, items)
    near = lambda name: min(range(2), key=lambda i: math.dist(items[i][:2], {'R1': (2.2, 1.5), 'R2': (0.5, 1.5)}[name]))
    assert a['R1'] == near('R1') and a['R2'] == near('R2') and 'R3' not in a, a
    p = standoff(items[0], (0.6, 1.5), g.raw, g, 0.12, 0.08)
    assert p[1] > items[0][1] and math.dist(p, items[0][:2]) > items[0][2] + 0.12, p   # on the robot's side, clear
    # time cost: a slow robot right next to the item loses to a fast one further away
    speed = {'slow': 0.08, 'fast': 0.5}
    pos = {'slow': (0.5, 0.0), 'fast': (2.0, 0.0)}
    t = assign(pos, [(0.0, 0.0, 0.1)], lambda n, it: math.dist(pos[n], it[:2]) / speed[n])
    assert t == {'fast': 0}, t
    assert assign(pos, [(0.0, 0.0, 0.1)]) == {'slow': 0}, 'distance cost picks the nearer one'
    q = free_near((0.6, 0.35), g.raw, g)                                          # inside item A -> moved out
    assert q is not None and not g.raw[g.to_cell(q)[1], g.to_cell(q)[0]]
    import random
    r = assign_random({'a': (0, 0), 'b': (1, 0)}, [(0, 0, 0.1), (1, 0, 0.1), (2, 0, 0.1)], random.Random(0))
    assert len(r) == 2 and len(set(r.values())) == 2 and set(r) == {'a', 'b'}, r
    print('tasks ok', [tuple(round(v, 2) for v in it) for it in items], a)

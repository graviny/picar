from collections import deque
import cv2
import numpy as np


class ObstacleMap:
    """Depth -> height above floor -> 2D occupancy grid. grid[iy, ix], iy along +y.
    self.raw = environment only (all robots masked out). occupancy() adds the other robots
    and inflates for one robot's size."""

    def __init__(self, cfg, cal, shape):
        m = cfg['map']
        self.cal, self.cell, self.s = cal, m['cell_m'], m['stride']
        self.x0, self.y0 = m['x_range'][0], m['y_range'][0]
        self.nx = int(round((m['x_range'][1] - self.x0) / self.cell))
        self.ny = int(round((m['y_range'][1] - self.y0) / self.cell))
        self.hmin, self.hmax, self.minpts = m['obstacle_height_m'], m['max_height_m'], m['min_points']
        self.hist, self.minhits = deque(maxlen=m['history']), m['min_hits']
        self.margin = m['inflate_margin_m']
        # pixel rays (pinhole, aligned depth is in color frame) for the subsampled grid
        K = cal.K
        v, u = np.mgrid[0:shape[0]:self.s, 0:shape[1]:self.s]
        self.rx, self.ry = (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]
        self.temp = []                                   # (x, y, r, expires_at)
        self.raw = np.zeros((self.ny, self.nx), bool)

    def to_cell(self, xy):
        xy = np.asarray(xy, float)
        return np.floor((xy - (self.x0, self.y0)) / self.cell).astype(int)

    def to_xy(self, cells):
        return (np.asarray(cells, float) + 0.5) * self.cell + (self.x0, self.y0)

    def inside(self, c):
        return 0 <= c[0] < self.nx and 0 <= c[1] < self.ny

    def add_temp(self, x, y, r, until):
        self.temp.append((x, y, r, until))

    def _disk(self, g, x, y, r, val):
        c = self.to_cell((x, y))
        cv2.circle(g, (int(c[0]), int(c[1])), int(np.ceil(r / self.cell)), val, -1)

    def update(self, depth, robot_masks, now):
        """robot_masks: [(x, y, r)] of every visible robot, cut out of the depth obstacles."""
        z = depth[::self.s, ::self.s]
        ok = z > 0
        P = np.stack([self.rx * z, self.ry * z, z], -1)[ok]
        F = (P - self.cal.t) @ self.cal.R                # camera -> floor frame
        F[:, 2] -= self.cal.floor_h[ok]                  # remove per-pixel floor bias
        F = F[(F[:, 2] > self.hmin) & (F[:, 2] < self.hmax)]
        c = self.to_cell(F[:, :2])
        ok = (c[:, 0] >= 0) & (c[:, 0] < self.nx) & (c[:, 1] >= 0) & (c[:, 1] < self.ny)
        cnt = np.bincount(c[ok, 1] * self.nx + c[ok, 0], minlength=self.nx * self.ny)
        self.hist.append((cnt >= self.minpts).reshape(self.ny, self.nx))
        raw = (np.sum(self.hist, 0) >= self.minhits).astype(np.uint8)
        for x, y, r in robot_masks:
            self._disk(raw, x, y, r, 0)
        self.temp = [o for o in self.temp if o[3] > now]
        for x, y, r, _ in self.temp:
            self._disk(raw, x, y, r, 1)
        self.raw = raw.astype(bool)

    def occupancy(self, others, radius):
        """others: [(x, y, r)] robots to treat as obstacles. -> (raw, inflated) for a robot of `radius`."""
        raw = self.raw.astype(np.uint8)
        for x, y, r in others:
            self._disk(raw, x, y, r, 1)
        # exact center-to-center distance to the nearest obstacle cell (a disk kernel rounded the
        # radius UP to whole 5 cm cells, painting up to one extra cell of orange)
        dist = cv2.distanceTransform((raw == 0).astype(np.uint8), cv2.DIST_L2, 5) * self.cell
        return raw.astype(bool), dist < radius + self.margin

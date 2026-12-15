import math
import cv2
import numpy as np


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class TagDetector:
    """One cv2.aruco detector per dictionary, run once per frame for all robots."""

    def __init__(self, dicts):
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.dets = {d: cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, d)), p)
                     for d in set(dicts)}

    def detect(self, gray):
        """-> {(dict_name, id): 4x2 corners (TL, TR, BR, BL of the tag)}"""
        out = {}
        for name, det in self.dets.items():      # threading these was slower: cv2 already uses all cores
            co, ids, _ = det.detectMarkers(gray)
            for c, i in zip(co, [] if ids is None else ids.ravel()):
                out[(name, int(i))] = c[0]
        return out


class Localizer:
    """Robot tag -> (x, y, theta) of the robot reference point in the floor frame."""

    def __init__(self, r, tracking, cal):
        self.cal, self.key, self.h = cal, (r['tag_dict'], r['tag_id']), r['tag_height_m']
        self.off = np.array([r['offset_forward_m'], r['offset_left_m']])
        self.hoff = math.radians(r['heading_offset_deg'])
        self.alpha, self.timeout = tracking['pose_alpha'], tracking['lost_timeout_s']
        self.est, self.t, self.corners = None, 0.0, None

    def update(self, dets, t):
        self.corners = dets.get(self.key)
        if self.corners is None:
            return self.pose(t)
        # parallax: the tag sits tag_height above the floor, intersect pixel rays with that plane
        c = self.cal.pix_at_height(np.vstack([self.corners.mean(0), self.corners]), self.h)
        ctr, tl, tr, br, bl = c
        fwd = (tl + tr) / 2 - (bl + br) / 2           # tag "up" edge direction
        th = math.atan2(fwd[1], fwd[0]) + self.hoff
        ct, st = math.cos(th), math.sin(th)
        x = ctr[0] + ct * self.off[0] - st * self.off[1]
        y = ctr[1] + st * self.off[0] + ct * self.off[1]
        if self.est is None or t - self.t > self.timeout:
            self.est = np.array([x, y, th])
        else:
            a, e = self.alpha, self.est
            self.est = np.array([e[0] + a * (x - e[0]), e[1] + a * (y - e[1]), wrap(e[2] + a * wrap(th - e[2]))])
        self.t = t
        return self.pose(t)

    def pose(self, t):
        return None if self.est is None or t - self.t > self.timeout else tuple(self.est)

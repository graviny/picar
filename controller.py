import math
import numpy as np


class _Follower:
    """Shared path bookkeeping. Pose = robot reference point (x, y, theta)."""

    def __init__(self, r, c):
        self.r, self.c = r, c
        self.path, self.i = None, 0

    def set_path(self, path):
        self.path, self.i = np.asarray(path, float), 0
        self.rev, self.rev_from, self.fwd_from = False, None, None

    def deviation(self, pose):
        return float(np.min(np.hypot(*(self.path - pose[:2]).T))) if self.path is not None else 0.0

    def _track(self, pose, Ld):
        """advance closest index (forward only), -> (goal_dist, dist array from i, lookahead point)"""
        p, (x, y, _) = self.path, pose
        win = p[self.i:self.i + 40]
        self.i += int(np.argmin(np.hypot(*(win - (x, y)).T)))
        d = np.hypot(*(p[self.i:] - (x, y)).T)
        far = np.nonzero(d >= Ld)[0]
        return math.hypot(p[-1, 0] - x, p[-1, 1] - y), d, (p[self.i + far[0]] if len(far) else p[-1])

    @staticmethod
    def _local(pose, q):
        x, y, th = pose
        return (math.cos(th) * (q[0] - x) + math.sin(th) * (q[1] - y),
                -math.sin(th) * (q[0] - x) + math.cos(th) * (q[1] - y))

    def _goal_speed(self, speed, goal_d):
        c = self.c
        if goal_d < c['slow_radius_m']:
            speed *= goal_d / c['slow_radius_m']
        return round(max(c['speed_min'], min(c['speed_max'], speed)), 1)


class PurePursuit(_Follower):
    """Front-steer car (PiCar-B2). Pose = rear-axle center. -> speed %, steer deg (+ = left)."""

    def __init__(self, r, c):
        super().__init__(r, c)
        self.Rmin, self.smax = r['min_turn_radius_m'], r['steer_max_deg']
        # effective wheelbase from the measured full-lock radius (wheels slip: 0.105 m theory -> ~0.2 m)
        self.L, self.k = self.Rmin * math.tan(math.radians(self.smax)), r['steer_gain']

    def step(self, pose, can_reverse=True):
        """-> (speed, steer, lookahead_xy, done). can_reverse=False when the map shows something behind."""
        c, p = self.c, self.path
        x, y, _ = pose
        speed = c['speed_cruise']
        Ld = c['lookahead_min_m'] + (c['lookahead_max_m'] - c['lookahead_min_m']) * speed / c['speed_max']
        goal_d, d, la = self._track(pose, Ld)
        if goal_d < c['goal_tol_m']:
            return 0, 0, p[-1], True
        lx, ly = self._local(pose, la)
        alpha = math.atan2(ly, lx)

        # three-point turn: a path point one turning-diameter ahead (or the goal) is behind, or inside
        # the full-lock circle (forward can only orbit it) -> back up with opposite lock, which swings
        # the nose toward it, then go forward again
        R = self.Rmin * 1.1
        far2 = np.nonzero(d >= 2 * R)[0]
        tx, ty = self._local(pose, p[self.i + far2[0]] if len(far2) else p[-1])
        unreachable = tx < 0 or math.hypot(tx, abs(ty) - R) < R
        talpha = math.atan2(ty, tx)
        moved = lambda p0: math.hypot(x - p0[0], y - p0[1])
        if self.rev:
            if not can_reverse or moved(self.rev_from) > c['reverse_max_m'] or \
                    (not unreachable and abs(talpha) < math.radians(60)):
                self.rev, self.fwd_from = False, (x, y)
        elif unreachable and can_reverse and (self.fwd_from is None or moved(self.fwd_from) > 0.15):
            self.rev, self.rev_from = True, (x, y)
        if self.rev:
            return -c['speed_reverse'], (-self.smax if ty >= 0 else self.smax), la, False

        kappa = 2 * math.sin(alpha) / max(math.hypot(lx, ly), 1e-3)
        # bicycle model: wheel angle δ = atan(L·κ), so full lock gives exactly 1/Rmin; steer cmd ≈ δ (× gain)
        delta = math.degrees(math.atan(self.L * kappa))
        steer = max(-self.smax, min(self.smax, delta * self.k))
        speed *= 1 - 0.4 * min(1.0, abs(kappa) * self.Rmin)     # slow down on tight curvature
        return self._goal_speed(speed, goal_d), round(steer, 1), la, False


class DiffPursuit(_Follower):
    """Skid-steer car (PiCar-4WD, no steering servo): turns by changing heading.
    Heading error to the lookahead point > turn_in_place_deg -> rotate in place, else drive and
    correct proportionally. -> (speed %, turn, lookahead, done), turn + = counter-clockwise (left)."""

    def step(self, pose, can_reverse=True):
        c, r = self.c, self.r
        goal_d, _, la = self._track(pose, c['lookahead_min_m'])
        if goal_d < c['goal_tol_m']:
            return 0, 0, self.path[-1], True
        lx, ly = self._local(pose, la)
        err = math.degrees(math.atan2(ly, lx))
        turn = max(-r['turn_max'], min(r['turn_max'], r['turn_kp'] * err))
        if abs(err) > r['turn_in_place_deg']:
            return 0, round(turn if abs(turn) >= r['turn_min'] else math.copysign(r['turn_min'], err), 1), la, False
        speed = c['speed_cruise'] * math.cos(math.radians(err))
        return self._goal_speed(speed, goal_d), round(turn, 1), la, False


def make_follower(r, c):
    return DiffPursuit(r, c) if r['drive'] == 'differential' else PurePursuit(r, c)


def sim_step(pose, speed, steer, dt, r, mps_at_100):
    """Kinematics for --sim and the self-checks.
    ackermann: wheel slip as on the real car (full lock -> min_turn_radius_m).
    differential: turn command -> yaw rate, turn_max = sim_yaw_dps_at_max."""
    v = speed / 100 * mps_at_100
    x, y, th = pose
    if r['drive'] == 'differential':
        w = math.radians(steer / r['turn_max'] * r['sim_yaw_dps_at_max'])
    else:
        lim = math.radians(r['steer_max_deg'])
        delta = max(-lim, min(lim, math.radians(steer / r['steer_gain'])))
        w = v * math.tan(delta) / math.tan(lim) / r['min_turn_radius_m']
    return (x + v * math.cos(th) * dt, y + v * math.sin(th) * dt, th + w * dt)


if __name__ == '__main__':
    import yaml
    cfg = yaml.safe_load(open('config.yaml', encoding='utf-8'))
    mps = cfg['sim']['mps_at_100']
    bots = {r['drive']: r for r in cfg['robots']}

    def drive(f, r, pose, goal, steps=3000):
        f.set_path(np.linspace(pose[:2], goal, 20))
        backed = False
        for _ in range(steps):
            s, st, _, done = f.step(pose)
            if done:
                return pose, backed
            backed |= s < 0
            pose = sim_step(pose, s, st, 0.05, r, mps)
        raise AssertionError((goal, pose))

    r = bots['ackermann']
    pp = make_follower(r, {**cfg['control'], **r.get('control', {})})
    xs = np.linspace(0, 3, 61)
    pp.set_path(np.column_stack([xs, 0.6 * np.sin(xs / 3 * math.pi / 2)]))   # gentle left bend
    pose = (0.0, -0.1, 0.0)
    for _ in range(2000):
        s, st, _, done = pp.step(pose)
        if done:
            break
        assert -30 <= st <= 30
        pose = sim_step(pose, s, st, 0.05, r, mps)
    assert done, pose
    pp.set_path(np.linspace((0, 0), (1, 0.6), 20))
    assert pp.step((0, 0, 0))[1] > 0, 'target on the left must give + steer'
    for goal in [(-0.6, 0.1), (0.05, 0.4), (-0.3, -0.5)]:   # behind / tight side -> must back up
        assert drive(pp, r, (0.0, 0.0, 0.0), goal)[1], goal
    pp.set_path(np.linspace((0, 0), (-0.6, 0), 20))
    assert pp.step((0, 0, 0), can_reverse=False)[0] > 0, 'no reversing when the rear is blocked'

    r = bots['differential']
    dp = make_follower(r, {**cfg['control'], **r.get('control', {})})
    dp.set_path(np.linspace((0, 0), (0, 1), 20))
    s, st, _, _ = dp.step((0, 0, 0))
    assert s == 0 and st > 0, 'target 90 deg left -> rotate in place counter-clockwise'
    for goal in [(1.0, 0.3), (-0.8, 0.2), (0.0, -0.6)]:
        pose, backed = drive(dp, r, (0.0, 0.0, 0.0), goal)
        assert not backed
    print('controller ok')

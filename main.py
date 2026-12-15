"""Several PiCars on one floor: click a point -> A* -> path following -> that car.
keys: 1/2/3 = select car | click = goal for the selected car | space = stop/resume all
      t = register NEW inbound boxes; free robots take them (least travel time) to a free storage slot
          (middle column); after store_wait_s each stored box is taken to a free outbound slot (right column)
      o = outbound truck left (right column cleared) | a/s/d/f = only O1/O2/O3/O4 left
      p = assignment policy: eta (least total travel time) <-> random (baseline); results in runtime/wes_log.csv
      5,6,7,8,9,0 = re-add demo box #1..#6 (the first 6 boxes t found) as new inbound items
      h = everyone home
      m = manual drive of the selected car (w/s speed, a/d steer/turn, x zero) | c = clear goal | q = quit
--sim : no PiCar, kinematic models drive virtual robots over the live camera image / obstacle map."""
import argparse
import csv
import random
import getpass
import math
import os
import sys
import time
from collections import deque

import cv2
import numpy as np
import yaml

import calib
from camera import Camera
from controller import make_follower
from localization import Localizer, TagDetector
from obstacle_map import ObstacleMap
from picar_client import PicarClient, SimCar, VacuumClient
from planner import plan
from tasks import assign, assign_random, find_color_items, find_items, standoff, vivid_mask

COLORS = [(255, 255, 0), (0, 255, 255), (255, 0, 255), (0, 255, 0)]


class Robot:
    def __init__(self, r, cfg, cal, sim, color):
        self.r, self.name, self.color = r, r['name'], color
        self.c = {**cfg['control'], **r.get('control', {})}
        self.loc = Localizer(r, cfg['tracking'], cal)
        self.f = make_follower(r, self.c)
        if sim:
            self.car = None
        elif r.get('kind') == 'vacuum':
            # token: env VACUUM_TOKEN, else asked once at startup; never written to disk
            token = os.environ.get('VACUUM_TOKEN') or getpass.getpass(f"{r['name']} token (32 hex, hidden): ").strip()
            self.car = VacuumClient(r['ip'], token, r['vacuum_max_mps'], r.get('turn_sign', 1))
        else:
            self.car = PicarClient(r['url'], cfg['cmd_hz'], r.get('cmd_format', 'speed_steer'))
        self.pose = self.goal = self.path = self.la = None
        self.replan, self.msg, self.blocked, self.escal, self.last_check = False, '', deque(), 0, 0.0
        self.manual, self.man = False, [0, 0]
        self.raw = self.infl = None
        self.stall = self.recover = None              # stuck detection / back-up recovery state
        self.wait_since = None                        # waiting for another robot since (deadlock breaking)
        self.nopath_since = None                      # no path since (deadlock breaking)
        self.job = None                               # t: {'label', 'phase': to_item/loading/to_drop/done, 'drop', 'until'}
        self.load_s = cfg['tasks']['load_s']
        self.home = tuple(r['home'])                  # waiting spot (left side of the floor)
        self.speed_est = r['est_speed_mps']           # m/s, refined online from how fast it actually moves
        self.prev, self.last_cmd, self.odo = None, (0, 0), 0.0

    def learn_speed(self, now):
        """Running average of measured forward speed while driving (camera poses, not commands)."""
        if self.pose is not None and self.prev is not None:
            step = math.dist(self.pose[:2], self.prev[:2])
            if step < 0.3:                              # ignore tag jumps
                self.odo += step                        # total distance driven (policy comparison)
        if self.pose is not None and self.prev is not None and self.last_cmd[0] > 0:
            (px, py, pt), dt = self.prev, now - self.prev[2]
            if 0.03 < dt < 0.5:
                v = math.dist(self.pose[:2], (px, py)) / dt
                if 0.02 < v < 2.0:                      # ignore standing still / tag jumps
                    self.speed_est += 0.05 * (v - self.speed_est)
        self.prev = None if self.pose is None else (self.pose[0], self.pose[1], now)

    def travel_time(self, xy):
        """Seconds to reach xy: start-up (vacuum re-enters manual mode) + turning to face it + driving."""
        x, y, th = self.pose
        turn = abs(math.degrees((math.atan2(xy[1] - y, xy[0] - x) - th + math.pi) % (2 * math.pi) - math.pi))
        start = self.r.get('est_start_s', 0.0) if self.job is None else 0.0
        return start + turn / self.r['est_turn_dps'] + math.dist((x, y), xy) / max(self.speed_est, 0.02)

    def set_goal(self, xy):
        self.goal, self.replan, self.escal, self.msg = tuple(xy), True, 0, 'goal (%.2f, %.2f)' % tuple(xy)
        if hasattr(self.car, 'rearm'):
            self.car.rearm()                         # vacuum: clear a previous fault on a new click

    @property
    def steer_lim(self):
        return self.r['turn_max'] if self.r['drive'] == 'differential' else self.r['steer_max_deg']


def handle_events(R, omap, now):
    c = R.c
    while not R.car.events.empty():
        e = R.car.events.get()
        if e.get('event') == 'avoid_done':
            R.replan = True
            if e.get('result') == 'blocked':
                R.blocked.append(now)
    while R.blocked and now - R.blocked[0] > c['blocked_window_s']:
        R.blocked.popleft()
    if len(R.blocked) >= c['blocked_count'] and R.pose is not None:
        R.blocked.clear()
        R.escal += 1
        if R.escal >= 2:
            R.goal = R.path = None
            R.msg = 'BLOCKED repeatedly -> stopped. clear the way and click again'
        else:
            x, y, th = R.pose
            omap.add_temp(x + 0.25 * math.cos(th), y + 0.25 * math.sin(th), 0.15, now + c['temp_obstacle_s'])
            R.replan, R.msg = True, 'blocked x3: marked temp obstacle ahead, replanning'


def update_plan(R, omap, pc, now):
    if R.goal is None or R.pose is None or R.manual:
        return
    xy = np.array(R.pose[:2])
    need = R.replan or (R.path is not None and R.f.deviation(R.pose) > pc['replan_dev_m'])
    if not need and now - R.last_check > pc['check_every_s']:
        R.last_check = now
        if R.path is None:
            need = True
        else:                                        # new obstacle (or the other car) on the remaining path?
            rest = R.path[R.f.i:]
            rest = rest[(np.hypot(*(rest - xy).T) > 0.3) & (np.hypot(*(rest - R.goal).T) > 0.2)]
            cc = omap.to_cell(rest)
            need = len(cc) > 0 and bool(R.infl[cc[:, 1], cc[:, 0]].any())
    if need:
        R.replan = False
        R.path = plan(omap, R.raw, R.infl, xy, R.goal, R.r['radius_m'], pc)
        if R.path is None:
            R.msg = 'NO PATH to goal'
        else:
            R.f.set_path(R.path)


def control(R, robots, omap, paused, now):
    R.la = None
    if R.manual:
        return R.man
    if R.pose is None or paused or R.goal is None:
        R.stall = R.recover = R.nopath_since = None
        return 0, 0
    c = R.c
    x, y, th = R.pose
    # rear has no ultrasonic: only back up if the map shows nothing 0.15-0.45 m behind
    back = omap.to_cell([(x - d * math.cos(th), y - d * math.sin(th)) for d in (0.15, 0.25, 0.35, 0.45)])
    can_rev = all(omap.inside(q) and not R.raw[q[1], q[0]] for q in back)

    # stuck recovery / yielding in progress: back up a bit, then replan from wherever we ended up
    if R.recover is not None:
        (x0, y0), t0, steer = R.recover
        if math.hypot(x - x0, y - y0) >= c['recover_m'] or now - t0 > c['recover_timeout_s'] or not can_rev:
            R.recover, R.replan, R.msg = None, True, 'backed up, replanning'
        else:
            return -c['speed_reverse'], steer

    if R.path is None:
        # NO PATH because an EARLIER robot in the list stands on our goal (two robots each parked on the other's
        # goal froze forever in simulation): after deadlock_s the later one backs off.
        R.stall = None
        blk = next((o for o in robots if o is not R and o.pose is not None and robots.index(o) < robots.index(R)
                    and math.dist(o.pose[:2], R.goal) < R.r['radius_m'] + o.r['radius_m'] + 0.05), None)
        if blk is None:
            R.nopath_since = None
        else:
            R.nopath_since = R.nopath_since or now
            if now - R.nopath_since > c['deadlock_s'] and can_rev:
                R.nopath_since = None
                side = -math.sin(th) * (blk.pose[0] - x) + math.cos(th) * (blk.pose[1] - y)
                lim = R.steer_lim if R.r['drive'] == 'ackermann' else 0
                R.recover = ((x, y), now, lim if side >= 0 else -lim)
                R.msg = f'yielding to {blk.name}'
                return -c['speed_reverse'], R.recover[2]
        return 0, 0

    sp, st, R.la, done = R.f.step(R.pose, can_rev)
    if done:
        R.goal, R.path, R.msg = None, None, 'GOAL reached'
        R.stall = None
        advance_job(R, now)
        return 0, 0

    # 1) never drive into another robot that is working (moving/loading) right ahead of us.
    #    Idle robots are skipped: the path already goes around them (waiting on one parked beside the route
    #    froze a robot forever in simulation). Waiting longer than deadlock_s: replan, and if the two robots
    #    block each other the later one in the list backs off so the earlier one can pass.
    blocker = None
    for o in robots:
        if o is R or o.pose is None or o.job is None or sp == 0:
            continue
        lx = math.cos(th) * (o.pose[0] - x) + math.sin(th) * (o.pose[1] - y)
        ly = -math.sin(th) * (o.pose[0] - x) + math.cos(th) * (o.pose[1] - y)
        near = math.hypot(lx, ly) < R.r['radius_m'] + o.r['radius_m'] + c['robot_gap_m'] + 0.1
        if near and lx * sp > 0 and abs(ly) < R.r['radius_m'] + o.r['radius_m']:
            blocker = o
            break
    if blocker is not None:
        R.stall = None                               # standing still on purpose is not "stuck"
        R.wait_since = R.wait_since or now
        if now - R.wait_since > c['deadlock_s']:
            R.wait_since, R.replan = now, True
            # the later robot yields; so does anyone waiting on a robot that has no path at all (it can't
            # move away by itself -- usually because WE are standing on its goal)
            if (robots.index(R) > robots.index(blocker) or blocker.path is None) and can_rev:
                lim = R.steer_lim if R.r['drive'] == 'ackermann' else 0
                side = -math.sin(th) * (blocker.pose[0] - x) + math.cos(th) * (blocker.pose[1] - y)
                R.recover = ((x, y), now, lim if side >= 0 else -lim)     # back off, nose away from it
                R.msg = f'yielding to {blocker.name}'
                return -c['speed_reverse'], R.recover[2]
        R.msg = f'waiting for {blocker.name}'
        return 0, st if R.r['drive'] == 'differential' else 0
    R.wait_since = None

    # 2) stuck: driving forward but not moving (car's own slow-down near an obstacle, wheel stuck, ...)
    if sp > 0 and R.car.status.get('state') != 'avoiding' and getattr(R.car, 'ready', True):
        if R.stall is None or math.hypot(x - R.stall[0][0], y - R.stall[0][1]) > c['stall_move_m']:
            R.stall = ((x, y), now)
        elif now - R.stall[1] > c['stall_s']:
            R.stall = None
            if can_rev:
                # front-steer car: back up with opposite lock so the nose swings toward the path
                ly = -math.sin(th) * (R.la[0] - x) + math.cos(th) * (R.la[1] - y)
                lim = R.steer_lim if R.r['drive'] == 'ackermann' else 0
                R.recover = ((x, y), now, -lim if ly >= 0 else lim)
                R.msg = 'stuck -> backing up'
                return -c['speed_reverse'], R.recover[2]
            R.msg = 'stuck and rear blocked'
    else:
        R.stall = None
    return sp, st


# ---- mini WES ---------------------------------------------------------------------------------
# Floor tag rectangle as a small warehouse: bottom = inbound boxes, left = robot homes, middle column =
# storage slots, right column = outbound slots. Robots don't carry: they stop at the box for load_s,
# drive to the target slot and stop; a person moves the box there.
#   inbound --(putaway)--> stored --(store_wait_s later)--> outbound --(pick)--> shipped --(o key)--> gone
# item: {'label', 'xy' (where the box is), 'r', 'state', 'robot', 'slot' (slot it sits in),
#        'target' (slot it is being moved to, reserved), 'since' (time it was stored)}
QUEUED = {'inbound': ('to_storage', 'storage'), 'outbound': ('to_outbound', 'outbound')}


def slot_grid(spec):
    """A column of slots: x fixed, y from y_from to y_to every step (config tasks.storage / tasks.outbound)."""
    return [(float(spec['x']), float(y)) for y in np.arange(spec['y_from'], spec['y_to'] + 1e-9, spec['step'])]

def update_floor_tags(dets, cal, floor, S):
    """Remember where each floor tag was last seen (a robot or person may cover one at any moment).
    Their printed paper is flat but makes depth spikes and black/white spots: never an obstacle or an item."""
    tags = S.setdefault('floor_tags', {})
    for i in floor['ids']:
        c = dets.get((floor['dict'], i))
        if c is not None:
            tags[i] = tuple(cal.pix2floor([c.mean(0)])[0])
    return list(tags.values())


def scan_now(robots, omap, cfg, S, img, cal):
    """t key, with everything the scan needs from the current frame."""
    tc = cfg['tasks']
    masks = [(*R.pose[:2], R.r['mask_radius_m'] + 0.05) for R in robots if R.pose is not None]
    vivid = S['vivid'] if S.get('vivid') is not None else vivid_mask(img, tc['color_sat_min'], tc['dark_v_max'], tc['bright_v_min'])
    colors = find_color_items(vivid >= 0.3, cal, tc['area'], masks, tc['color_min_px'])
    scan_items(robots, omap, tc, S, list(S.get('floor_tags', {}).values()), colors)


def scan_items(robots, omap, tc, S, tags_xy=(), color_items=()):
    """t key: add blobs that are not already known (pending/assigned items, delivered boxes at drops).
    Items come from depth (anything >= obstacle height) plus vivid color spots (flat things like pen caps).
    Labels are letters A, B, C...: color names were tried and dropped -- printed multi-color boxes flipped
    between pink/red/orange/gray with the light and the visible face, even after white-balancing."""
    items = S.setdefault('items', [])
    # boxes we already know (incl. ones sitting in slots) and slots a box is on its way to
    known = [it['xy'] for it in items if it['state'] != 'gone'] + [it['target'] for it in items if it['target']]
    known += [sp['xy'] for sp in S.get('spawn', [])]   # the physical demo boxes stay put at the bottom
    found = find_items(omap, tc['area'], tc['min_cells'])
    found += [c for c in color_items if all(math.dist(c[:2], d[:2]) > max(d[2], 0.1) for d in found)]  # same thing seen twice
    found.sort(key=lambda f: f[0])                   # left to right on screen: A, B, C... and keys 5, 6, 7...
    new = 0
    for cx, cy, r in found:
        if any(math.dist((cx, cy), k) < tc['same_item_m'] for k in known):
            continue
        if any(math.dist((cx, cy), k) < tc['floor_tag_ignore_m'] for k in tags_xy):
            continue
        n = len(items)
        label = chr(ord('A') + n % 26) + (str(n // 26) if n >= 26 else '')
        items.append({'xy': (cx, cy), 'r': r, 'label': label, 'state': 'inbound', 'robot': None,
                      'slot': None, 'target': None, 'since': 0.0, 't_in': S.get('now', 0.0)})
        new += 1                                     # (blobs of one scan are already distinct: don't compare them)
        if len(S.setdefault('spawn', [])) < 6:       # first 6 boxes can be re-added later with keys 5..0
            S['spawn'].append({'xy': (cx, cy), 'r': r})
    S['paused'] = False
    for R in robots:                                 # t = hand every robot back to autonomy
        R.manual, R.man = False, [0, 0]
    S['task_msg'] = f"t: {new} new item(s), {sum(it['state'] == 'inbound' for it in items)} inbound waiting"


def respawn(S, k):
    """Keys 5,6,7,8,9,0: put demo box k (0-5) back on the floor as a NEW inbound item, at its original spot,
    without anyone placing a new box. Skipped if an item is still waiting/being picked there."""
    spawn = S.get('spawn', [])
    if k >= len(spawn):
        S['task_msg'] = f'no demo box #{k + 1} (press t first)'
        return
    sp, items = spawn[k], S.setdefault('items', [])
    if any(it['state'] in ('inbound', 'to_storage') and math.dist(it['xy'], sp['xy']) < 0.05 for it in items):
        S['task_msg'] = f'demo box #{k + 1} is already waiting'
        return
    n = len(items)
    label = chr(ord('A') + n % 26) + (str(n // 26) if n >= 26 else '')
    items.append({'xy': sp['xy'], 'r': sp['r'], 'label': label, 'state': 'inbound', 'robot': None,
                  'slot': None, 'target': None, 'since': 0.0, 't_in': S.get('now', 0.0)})
    S['task_msg'], S['paused'] = f'demo box #{k + 1} re-added as {label}', False


def ship_out(S, k):
    """Keys a,s,d,f: the box in outbound slot O1..O4 left (truck), so that slot is free again."""
    slots = S['slots']['outbound']
    if k >= len(slots):
        return
    for it in S.get('items', []):
        if it['state'] == 'shipped' and it['slot'] == slots[k]:
            it.update(state='gone', slot=None)
            S['task_msg'] = f"{it['label']} left from O{k + 1}"
            return
    S['task_msg'] = f'O{k + 1} is empty'


def robot_occupancy(R, robots, omap, S, tc):
    """Obstacles for robot R: depth map + the other robots + EVERY storage/outbound slot (robots never drive
    over a slot; they stop beside it to pick up / put down and a person moves the box)."""
    others = [(*o.pose[:2], o.r['radius_m']) for o in robots if o is not R and o.pose is not None]
    slots = [(*s, tc['slot_block_m']) for col in ('storage', 'outbound') for s in S['slots'][col]]
    R.raw, R.infl = omap.occupancy(others + slots, R.r['radius_m'])


def is_free(R):
    return R.pose is not None and R.infl is not None and not R.manual and (R.job is None or R.job['phase'] == 'to_home')


def dispatch(robots, omap, tc, S, now):
    """Queued jobs (inbound -> storage, outbound -> outbound column) to free robots, min total travel TIME
    from where each robot is now. A job waits if its column has no free slot."""
    items = S.get('items', [])
    for it in items:
        # flow 'store': a box ships store_wait_s after it was STORED.
        # flows 'order'/'crossdock': each box's outbound order is released store_wait_s after it ARRIVED
        it['ordered'] = now - (it['since'] if S['flow'] == 'store' else it['t_in']) >= tc['store_wait_s']
        if it['state'] == 'stored' and it['ordered']:
            it['state'] = 'outbound'
    queued = [it for it in items if it['state'] in QUEUED]
    free = {R.name: R.pose[:2] for R in robots if is_free(R)}
    if not queued or not free:
        return
    taken = {s for it in items if it['state'] != 'gone' for s in (it['slot'], it['target']) if s}
    by_name = {R.name: R for R in robots}
    eta = lambda name, it: by_name[name].travel_time(it[:2])
    cand = [(*it['xy'], it['r']) for it in queued]
    pairs = assign_random(free, cand, S['rng']) if S['policy'] == 'random' else assign(free, cand, eta)
    for name, i in pairs.items():
        R, it = by_name[name], queued[i]
        moving, column = QUEUED[it['state']]
        # dynamic cross-dock (graviny/capstone experiment/cross-dock-20261213, dynamic_cross_dock): an inbound
        # box whose order is already waiting goes straight to a free outbound slot instead of into storage
        direct_slot = None
        if S['flow'] == 'crossdock' and it['state'] == 'inbound' and it['ordered']:
            direct_slot = xdock_cheaper(R, it['xy'], robots, S, tc, taken)
            if direct_slot is not None:
                moving, column, it['direct'] = 'to_outbound', 'outbound', True
        slots = [direct_slot] if direct_slot else [s for s in S['slots'][column] if s not in taken]
        if not slots:
            R.msg = f"{it['label']}: {column} column full"
            continue
        slot = min(slots, key=lambda s: math.dist(s, it['xy']))
        all_slots = S['slots']['storage'] + S['slots']['outbound']
        # a box in a slot is blocked out to slot_block_m: stop outside that, not inside it
        r_item = max(it['r'], tc['slot_block_m']) if it['slot'] else it['r']
        goal = standoff((*it['xy'], r_item), R.pose[:2], R.infl, omap, R.r['radius_m'], tc['gap_m'],
                        all_slots, R.r['radius_m'] + 0.1)
        # put down BESIDE the slot (all slots are no-go zones), on the side we arrive from
        drop = standoff((*slot, tc['slot_block_m']), it['xy'], R.infl, omap, R.r['radius_m'], tc['gap_m'],
                        all_slots, R.r['radius_m'] + 0.1)
        if goal is None or drop is None:
            R.msg = f"{it['label']}: no free spot {'around it' if goal is None else 'at ' + column}"
            continue
        taken.add(slot)
        it.update(state=moving, robot=name, target=slot)
        it.setdefault('who', []).append(name)
        eta_s = R.travel_time(it['xy'])                # before the job is set (start-up cost depends on it)
        R.set_goal(goal)
        R.job = {'item': it, 'label': it['label'], 'phase': 'to_item', 'drop': drop, 'until': 0.0}
        R.msg = f"-> {it['label']} for {column} (eta {eta_s:.0f}s)"


def xdock_cheaper(R, frm, robots, S, tc, taken):
    """The branch only cross-docks "when it is cheaper than taking the box from the shelf later":
    direct  = R drives frm -> nearest free outbound slot
    via store = R drives frm -> nearest free storage slot, later the FASTEST robot takes it storage -> outbound,
                plus one extra pick-up + put-down (2 x load_s).
    A slow robot (the vacuum) far from the outbound column usually loses, so its box goes to storage.
    Returns the outbound slot to use, or None."""
    outs = [s for s in S['slots']['outbound'] if s not in taken]
    stores = [s for s in S['slots']['storage'] if s not in taken]
    if not outs:
        return None
    out = min(outs, key=lambda s: math.dist(s, frm))
    if not stores:
        return out                                   # storage full: direct is the only way forward
    st = min(stores, key=lambda s: math.dist(s, frm))
    v = max(R.speed_est, 0.02)
    v_best = max(o.speed_est for o in robots)
    direct = math.dist(frm, out) / v
    via_store = math.dist(frm, st) / v + math.dist(st, out) / v_best + 2 * tc['load_s']
    # clearly cheaper only: a near tie still loses, because the outbound slot stays reserved (empty) for the
    # whole direct trip -- the slow vacuum's ~1 s "win" cost the others ~20 s waiting for that slot in simulation
    return out if direct < tc['xdock_margin'] * via_store else None


def crossdock_convert(R, omap, S, tc, now, robots=()):
    """Dynamic cross-dock in transit (dynamic_cross_dock_transit in the branch: "most of the gain"): a robot
    already taking an inbound box to storage gets its destination switched to a free outbound slot as soon as
    that box's order is released. No extra trip: storage is skipped."""
    j = R.job
    if S['flow'] != 'crossdock' or j is None or j['phase'] not in ('loading', 'to_drop'):
        return
    it = j['item']
    if it['state'] != 'to_storage' or now - it['t_in'] < tc['store_wait_s']:
        return
    taken = {s for o in S['items'] if o['state'] != 'gone' and o is not it for s in (o['slot'], o['target']) if s}
    slot = xdock_cheaper(R, R.pose[:2], robots or [R], S, tc, taken)
    if slot is None:
        return                                       # outbound full, or storage is cheaper: keep going
    all_slots = S['slots']['storage'] + S['slots']['outbound']
    drop = standoff((*slot, tc['slot_block_m']), R.pose[:2], R.infl, omap, R.r['radius_m'], tc['gap_m'],
                    all_slots, R.r['radius_m'] + 0.1)
    if drop is None:
        return
    it.update(state='to_outbound', target=slot, direct=True, converted=True)
    j['drop'] = drop
    if j['phase'] == 'to_drop':
        R.set_goal(drop)
    R.msg = f"cross-dock: {it['label']} -> outbound"


def advance_job(R, now):
    """Called when the robot reaches its goal."""
    j = R.job
    if j is None:
        return
    if j['phase'] == 'to_item':
        j['phase'], j['until'] = 'loading', now + R.load_s
        R.msg = f"picking up {j['label']} ({R.load_s:.0f} s)"
    elif j['phase'] == 'to_drop':
        j['phase'], j['until'] = 'unloading', now + R.load_s
        R.msg = f"putting down {j['label']} ({R.load_s:.0f} s)"
    elif j['phase'] == 'to_home':
        R.job, R.msg = None, 'waiting at home'


def job_tick(R, now):
    """After the loading pause head for the target slot; after the unloading pause the box counts as there."""
    j = R.job
    if j is None or now < j['until']:
        return
    if j['phase'] == 'loading':
        j['item']['slot'] = None                     # picked up: its old slot is empty now (no longer blocked)
        R.set_goal(j['drop'])
        j['phase'], R.msg = 'to_drop', f"carrying {j['label']} -> {j['item']['state'][3:]}"
    elif j['phase'] == 'unloading':
        it = j['item']                               # the person now moves the box into the target slot
        it.update(state='stored' if it['state'] == 'to_storage' else 'shipped', xy=it['target'],
                  slot=it['target'], target=None, robot=None, since=now)
        it['t_' + it['state']] = now                 # t_stored / t_shipped, for the policy comparison
        R.set_goal(R.home)
        j['phase'], R.msg = 'to_home', f"{j['label']} {it['state']} (move it by hand), going home"


def record_metrics(robots, S):
    """Shipped items -> runtime/wes_log.csv, and a running summary for the screen (compare policies)."""
    for it in S.get('items', []):
        if it.get('t_shipped') is not None and not it.get('logged'):
            it['logged'] = True
            st = it.get('t_stored')                  # None for a cross-docked box (never stored)
            row = {'flow': S['flow'], 'policy': S['policy'], 'label': it['label'], 't_in': round(it['t_in'], 2),
                   'direct': int(bool(it.get('direct'))), 'converted_in_transit': int(bool(it.get('converted'))),
                   'putaway_s': round(st - it['t_in'], 2) if st else '',
                   'store_to_ship_s': round(it['t_shipped'] - st, 2) if st else '',
                   'total_s': round(it['t_shipped'] - it['t_in'], 2), 'robots': '+'.join(it.get('who', []))}
            S.setdefault('done', []).append(row)
            os.makedirs('runtime', exist_ok=True)
            new_file = not os.path.exists('runtime/wes_runs.csv')
            with open('runtime/wes_runs.csv', 'a', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                if new_file:
                    w.writeheader()
                w.writerow(row)
    done = [d for d in S.get('done', []) if d['policy'] == S['policy'] and d['flow'] == S['flow']]
    odo = sum(R.odo for R in robots)
    S['metrics'] = (f"flow {S['flow']} | policy {S['policy']} (p) | shipped {len(done)}" +
                    (f" (direct {sum(d['direct'] for d in done)})" if S['flow'] == 'crossdock' else '') +
                    (f" | in->out avg {np.mean([d['total_s'] for d in done]):.1f}s" if done else '') +
                    f" | robots drove {odo:.1f}m")


def cancel_job(R):
    """The item goes back to its queue (slot reservation released)."""
    if R.job is not None and R.job['item'] is not None and R.job['phase'] != 'to_home':
        it = R.job['item']
        if it.get('direct'):                         # a cross-docked inbound box goes back to the inbound queue
            it.update(state='inbound', robot=None, target=None, direct=False, converted=False)
            return
        if it['slot'] is None and it['state'] == 'to_outbound':   # cancelled after pickup: back where it was
            it['slot'] = it['xy']
        it.update(state='inbound' if it['state'] == 'to_storage' else 'outbound', robot=None, target=None)


def send_home(R):
    cancel_job(R)
    R.set_goal(R.home)
    R.job, R.msg = {'item': None, 'label': '', 'phase': 'to_home', 'drop': None, 'until': 0.0}, 'going home'


def draw(img, cal, omap, robots, active, paused, fps, S):
    R = robots[active]
    if R.raw is not None:                            # selected car's view of the obstacles
        A = np.array([[omap.cell, 0, omap.x0 + omap.cell / 2], [0, omap.cell, omap.y0 + omap.cell / 2], [0, 0, 1]])
        g = np.zeros((omap.ny, omap.nx, 3), np.uint8)
        g[R.infl] = (0, 140, 255)
        g[R.raw] = (0, 0, 255)
        ov = cv2.warpPerspective(g, np.linalg.inv(cal.H) @ A, (img.shape[1], img.shape[0]), flags=cv2.INTER_NEAREST)
        m = cv2.cvtColor(ov, cv2.COLOR_BGR2GRAY) > 0          # cv2 blend: numpy masking cost ~25 ms/frame
        np.copyto(img, cv2.addWeighted(img, 0.55, ov, 0.45, 0), where=m[..., None])

    P = lambda xy: tuple(int(v) for v in cal.floor2pix([xy])[0])
    for o in robots:                                 # home spots on the left
        u, v = P(o.home)
        cv2.circle(img, (u, v), 16, o.color, 1, cv2.LINE_AA)
        cv2.putText(img, 'H', (u - 6, v + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, o.color, 1, cv2.LINE_AA)
    items = [it for it in S.get('items', []) if it['state'] != 'gone']
    in_slot = {it['slot']: it for it in items if it['slot']}
    for column, tag, scol in (('storage', 'S', (200, 200, 200)), ('outbound', 'O', (120, 220, 120))):
        for k, s in enumerate(S.get('slots', {}).get(column, [])):   # slot grid: S1.. middle, O1.. right
            u, v = P(s)
            cv2.rectangle(img, (u - 16, v - 16), (u + 16, v + 16), scol, 1)
            cv2.putText(img, f'{tag}{k + 1}', (u + 18, v + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, scol, 1, cv2.LINE_AA)
    col_of = {o.name: o.color for o in robots}
    for it in items:
        col = col_of.get(it['robot'], (255, 255, 255))
        (cx, cy), r = it['xy'], it['r']
        ring = [(cx + r * math.cos(a), cy + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 24)]
        cv2.polylines(img, [cal.floor2pix(ring).astype(np.int32)], True, col, 2, cv2.LINE_AA)
        if it['state'] == 'stored':
            ref = it['since'] if S['flow'] == 'store' else it['t_in']   # order released store_wait_s after ref
            wait = max(0.0, S['store_wait_s'] - (S['now'] - ref))
            label = f"{it['label']} stored {wait:.0f}s"
        else:
            label = it['label'] + (f" <- {it['robot']}" if it['robot'] else f"  ({it['state']})")
        u, v = P((cx, cy))
        cv2.putText(img, label, (u - 40, v), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, label, (u - 40, v), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
        if it['target']:                             # reserved slot it is heading to
            u, v = P(it['target'])
            cv2.rectangle(img, (u - 14, v - 14), (u + 14, v + 14), col, 2)
            cv2.putText(img, it['label'], (u - 6, v + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    lines = [f"fps {fps:.1f}  selected [{active + 1}] {R.name}  {'PAUSED (space)' if paused else ''}  {S.get('task_msg', '')}",
             S.get('metrics', '')]
    for i, o in enumerate(robots):
        if o.car is None:
            lines += [f'[{i + 1}] {o.name} waiting for tag', '']
            continue
        if o.path is not None:
            cv2.polylines(img, [cal.floor2pix(o.path).astype(np.int32)], False, o.color, 2)
        if o.goal is not None:
            cv2.circle(img, P(o.goal), 9, o.color, 2)
        if o.la is not None:
            cv2.circle(img, P(o.la), 6, o.color, -1)
        if o.loc.corners is not None:
            cv2.polylines(img, [o.loc.corners.astype(np.int32)], True, o.color, 2 if i == active else 1)
        if o.pose is not None:
            x, y, th = o.pose
            tip = P((x + 0.25 * math.cos(th), y + 0.25 * math.sin(th)))
            cv2.arrowedLine(img, P((x, y)), tip, o.color, 3 if i == active else 2, tipLength=0.3)
            cv2.putText(img, o.name, (tip[0] + 5, tip[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, o.color, 2)
        car, st = o.car, o.car.status
        bat = st.get('battery_v')
        mode = ' MANUAL %s' % (o.man,) if o.manual else (' REVERSE' if getattr(o.f, 'rev', False) and o.path is not None else '')
        lines += [
            f"[{i + 1}] {o.name} {'SIM' if isinstance(car, SimCar) else ('connected' if car.connected else 'DISCONNECTED ' + car.err[:50])}"
            + (f" rtt {car.rtt * 1000:.0f}ms" if car.rtt is not None else '')
            + ('' if o.pose is None else '  pose (%.2f, %.2f) %.0fdeg' % (o.pose[0], o.pose[1], math.degrees(o.pose[2]))
               ) + ('  pose LOST' if o.pose is None else '') + mode,
            f"     state {st.get('state')} dist {st.get('dist_cm')} speed {st.get('speed')} steer {st.get('steer')}"
            + (f" L {st.get('left')} R {st.get('right')}" if 'left' in st else '')
            + f" bat {bat}{'  !! LOW BATTERY' if bat is not None and bat < o.c['battery_warn_v'] else ''}"
            + f"  v~{o.speed_est:.2f}m/s  {o.msg}",
        ]
    # dark translucent panel behind the text instead of a black outline (the outline read as doubled text)
    w = max(cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0] for s in lines) + 20
    panel = img[0:24 * len(lines) + 12, 0:w]
    cv2.convertScaleAbs(panel, panel, 0.35)
    for i, s in enumerate(lines):
        col = robots[(i - 2) // 2].color if i >= 2 else (255, 255, 255)   # 2 header lines, then 2 per robot
        cv2.putText(img, s, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='config.yaml')
    ap.add_argument('--sim', action='store_true')
    ap.add_argument('--goal', action='append', default=[], help='NAME:x,y in meters (instead of clicking)')
    ap.add_argument('--frames', type=int, default=0, help='quit after N frames (test)')
    ap.add_argument('--snapshot', help='save the last GUI frame to this file')
    ap.add_argument('--headless', action='store_true')
    ap.add_argument('--tasks', type=int, default=0, help='press t automatically at frame N (test)')
    ap.add_argument('--policy', choices=['eta', 'random'], help='task assignment (default: config tasks.policy)')
    ap.add_argument('--flow', choices=['store', 'order', 'crossdock'],
                    help='store: ship store_wait_s after storing | order: an order is released store_wait_s after '
                         'arrival, stored boxes ship then | crossdock: like order + dynamic direct outbound '
                         '(skip storage when the order is already there, redirect in transit) (default: config tasks.flow)')
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding='utf-8'))
    if not os.path.exists(cfg['calib_file']):
        sys.exit('no calibration: run  python calib.py  first')
    cal = calib.load(cfg['calib_file'])
    cc = cfg['camera']

    robots, cam, last = [], None, None
    tcfg = cfg['tasks']
    S = dict(active=0, paused=False, now=0.0, store_wait_s=tcfg['store_wait_s'],
             slots={'storage': slot_grid(tcfg['storage']), 'outbound': slot_grid(tcfg['outbound'])},
             policy=a.policy or tcfg['policy'], rng=random.Random(tcfg['random_seed']),
             flow=a.flow or tcfg.get('flow', 'store'))

    def on_mouse(ev, u, v, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            robots[S['active']].set_goal(cal.pix2floor([(u, v)])[0])

    try:
        robots = [Robot(r, cfg, cal, a.sim, COLORS[i % 4]) for i, r in enumerate(cfg['robots'])]
        for g in a.goal:
            name, xy = g.split(':')
            next(R for R in robots if R.name == name).set_goal(tuple(map(float, xy.split(','))))
        cam = Camera(cc)
        tags = TagDetector([r['tag_dict'] for r in cfg['robots']] + [cfg['floor_tags']['dict']])
        omap = ObstacleMap(cfg, cal, (cc['color_h'], cc['color_w']))
        if not a.headless:
            cv2.namedWindow('picar')
            cv2.setMouseCallback('picar', on_mouse)
        fps, t_prev, n = 0.0, time.time(), 0
        while True:
            color, depth, now = cam.read()
            dets = tags.detect(cv2.cvtColor(color, cv2.COLOR_BGR2GRAY))
            for i, R in enumerate(robots):
                tag_pose = R.loc.update(dets, now)
                if a.sim:
                    if R.car is None and (tag_pose is not None or n > 30):   # start on the real tag if seen
                        R.car = SimCar(R.r, cfg['sim']['mps_at_100'], tag_pose or (0.5 + 0.6 * i, 0.9, 0.0))
                    R.pose = R.car.pose if R.car is not None else None
                else:
                    R.pose = tag_pose
            floor_xy = update_floor_tags(dets, cal, cfg['floor_tags'], S)
            ignore = cfg['tasks']['floor_tag_ignore_m']
            omap.update(depth, [(*R.pose[:2], R.r['mask_radius_m']) for R in robots if R.pose is not None]
                        + [(x, y, ignore) for x, y in floor_xy], now)
            # vivid-color pixels averaged over recent frames (t uses it for tiny flat items like pen caps)
            vm = vivid_mask(color, cfg['tasks']['color_sat_min'], cfg['tasks']['dark_v_max'], cfg['tasks']['bright_v_min'])
            S['vivid'] = vm if S.get('vivid') is None else cv2.addWeighted(S['vivid'], 0.75, vm, 0.25, 0)
            live = [R for R in robots if R.car is not None]   # --sim: car appears on the first tag sighting
            for R in live:
                robot_occupancy(R, robots, omap, S, cfg['tasks'])
            S['now'] = now
            if not S['paused']:
                dispatch(live, omap, cfg['tasks'], S, now)   # queued jobs -> robots that just became free
            for R in live:
                crossdock_convert(R, omap, S, cfg['tasks'], now, live)
                handle_events(R, omap, now)
                job_tick(R, now)
                update_plan(R, omap, cfg['planner'], now)
                R.learn_speed(now)
                R.last_cmd = control(R, robots, omap, S['paused'], now)
                R.car.set(*R.last_cmd)

            record_metrics(robots, S)
            n += 1
            fps = 0.9 * fps + 0.1 / max(1e-3, now - t_prev)
            t_prev = now
            if a.tasks and n == a.tasks:
                scan_now(robots, omap, cfg, S, color, cal)
            draw(color, cal, omap, robots, S['active'], S['paused'], fps, S)
            last = color
            if not a.headless:
                cv2.imshow('picar', color)
                k = cv2.waitKey(1) & 0xFF
                R = robots[S['active']]
                if k == ord('q'):
                    break
                if ord('1') <= k < ord('1') + len(robots):
                    S['active'] = k - ord('1')
                elif k == ord(' '):
                    S['paused'] = not S['paused']
                elif k == ord('t'):
                    scan_now(robots, omap, cfg, S, color, cal)
                elif k == ord('h'):                    # everyone home (a cancelled item goes back to the queue)
                    for o in robots:
                        send_home(o)
                elif k == ord('p'):                    # switch assignment policy: least travel time <-> random
                    S['policy'] = 'random' if S['policy'] == 'eta' else 'eta'
                elif k == ord('o'):                    # outbound truck left: the right column is empty again
                    for it in S.get('items', []):
                        if it['state'] == 'shipped':
                            it.update(state='gone', slot=None)
                elif k == ord('c'):
                    cancel_job(R)
                    R.goal = R.path = R.job = None
                elif k == ord('m'):
                    R.manual, R.man = not R.manual, [0, 0]
                    R.path, R.replan = None, True
                elif R.manual and k in map(ord, 'wsadx'):
                    sp, st = R.man
                    sp += {'w': 5, 's': -5}.get(chr(k), 0)
                    st += {'a': 5, 'd': -5}.get(chr(k), 0)          # + = left
                    lim_s, lim_t = R.c['speed_max'], R.steer_lim
                    R.man = [0, 0] if k == ord('x') else [max(-lim_s, min(lim_s, sp)), max(-lim_t, min(lim_t, st))]
                elif k in map(ord, '567890'):          # re-add demo box #1..#6 as a new inbound item
                    respawn(S, '567890'.index(chr(k)))
                elif k in map(ord, 'asdf'):            # outbound slot O1..O4 shipped out (not in manual mode)
                    ship_out(S, 'asdf'.index(chr(k)))
            if a.frames and n >= a.frames:
                break
    finally:
        for R in robots:
            if R.car is not None:
                R.car.close()                          # always send stop
        if cam is not None:
            cam.stop()
        if a.snapshot and last is not None:
            cv2.imwrite(a.snapshot, last)
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()

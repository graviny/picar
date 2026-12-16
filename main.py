"""Several PiCars on one floor: click a point -> A* -> path following -> that car.
keys: 1/2/3 = select car | click = goal for the selected car | space = stop/resume all
      l / Enter = [적재 완료]/[하역 완료] for the selected car (same as the phone button, see hmi.py)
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
from hmi import HMI
from warehouse_state import warehouse_state
from warehouse_simulation import report_missing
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
        self.confirm = cfg['tasks'].get('confirm', 'timer')          # button: wait for the worker's button
        self.depart_s = cfg['tasks'].get('depart_delay_s', 1.0)      # green light -> start driving after this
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


def control(R, robots, omap, paused, now, S=None, simulation=None):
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
        advance_job(R, now, S, simulation, robots)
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
    colors = find_color_items(vivid >= 0.3, cal, tc.get('inbound_area') or tc['area'], masks, tc['color_min_px'])
    scan_items(robots, omap, tc, S, list(S.get('floor_tags', {}).values()), colors)


def scan_items(robots, omap, tc, S, tags_xy=(), color_items=()):
    """t key: add blobs that are not already known (pending/assigned items, delivered boxes at drops).
    Items come from depth (anything >= obstacle height) plus vivid color spots (flat things like pen caps).
    Labels are letters A, B, C...: color names were tried and dropped -- printed multi-color boxes flipped
    between pink/red/orange/gray with the light and the visible face, even after white-balancing."""
    items = S.setdefault('items', [])
    # boxes we already know (incl. ones sitting in slots) and slots a box is on its way to
    known = [it['xy'] for it in items if it['state'] not in ('gone', 'missing') and not it.get('carried')]
    known += [it['target'] for it in items if it['target']]
    if tc.get('confirm') != 'button':                # timer mode: the physical demo boxes stay put at the bottom.
        known += [sp['xy'] for sp in S.get('spawn', [])]   # button mode: people really move them, a box there is new
    found = find_items(omap, tc.get('inbound_area') or tc['area'], tc['min_cells'])
    found += [c for c in color_items if all(math.dist(c[:2], d[:2]) > max(d[2], 0.1) for d in found)]  # same thing seen twice
    found.sort(key=lambda f: f[0])                   # left to right on screen: A, B, C... and keys 5, 6, 7...
    new = 0
    for cx, cy, r in found:
        if S.get('crossdock_test') and len(items) >= 2:
            break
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
    S['last_scan'] = (S.get('now', 0.0), [it['label'] for it in items[len(items) - new:]])


def respawn(S, k):
    """Keys 5,6,7,8,9,0: put demo box k (0-5) back on the floor as a NEW inbound item, at its original spot,
    without anyone placing a new box. Skipped if an item is still waiting/being picked there."""
    if S.get('crossdock_test'):
        return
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


def truck_left(S):
    """o key / [트럭 출발]: every shipped box left with the truck, the outbound column is empty again."""
    gone = [it for it in S.get('items', []) if it['state'] == 'shipped']
    for it in gone:
        it.update(state='gone', slot=None)
    S['task_msg'] = f'truck left with {len(gone)} box(es)'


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
    test = S.get('crossdock_test')
    for it in (() if test else items):
        # flow 'store': a box ships store_wait_s after it was STORED.
        # flows 'order'/'crossdock': each box's outbound order is released store_wait_s after it ARRIVED
        it['ordered'] = now - (it['since'] if S['flow'] == 'store' else it['t_in']) >= tc['store_wait_s']
        if it['state'] == 'stored' and it['ordered']:
            it['state'] = 'outbound'
    queued = [it for it in items if it['state'] in QUEUED and now >= it.get('retry_after', 0)]
    if test:
        # Keep the first box on the rack and start the second only after it is visible there.
        queued = [it for it in items[:2] if it['state'] == 'inbound'
                  and (it is items[0] or items[0]['state'] == 'stored')]
    free = {R.name: R.pose[:2] for R in robots if is_free(R)}
    if not queued or not free:
        return
    taken = {s for it in items if it['state'] != 'gone' for s in (it['slot'], it['target']) if s}
    by_name = {R.name: R for R in robots}
    eta = lambda name, it: by_name[name].travel_time(it[:2])
    cand = [(*it['xy'], it['r']) for it in queued]
    # Reserve the observed box for the robot already standing at it before global matching.
    pairs = {}
    for i, it in enumerate(queued):
        name = it.get('preferred_robot')
        if name in free and name not in pairs:
            pairs[name] = i
    remaining = [i for i, it in enumerate(queued) if i not in pairs.values()
                 and not it.get('preferred_robot')]
    available = {name: xy for name, xy in free.items() if name not in pairs}
    if remaining and available:
        candidates = [cand[i] for i in remaining]
        matches = (assign_random(available, candidates, S['rng']) if S['policy'] == 'random'
                   else assign(available, candidates, eta))
        pairs.update({name: remaining[i] for name, i in matches.items()})
    for name, i in pairs.items():
        R, it = by_name[name], queued[i]
        moving, column = QUEUED[it['state']]
        if it.get('recovery_outbound'):
            moving, column = 'to_outbound', 'outbound'
        # dynamic cross-dock (graviny/capstone experiment/cross-dock-20261213, dynamic_cross_dock): an inbound
        # box whose order is already waiting goes straight to a free outbound slot instead of into storage
        direct_slot = None
        if not test and S['flow'] == 'crossdock' and it['state'] == 'inbound' and it['ordered']:
            direct_slot = xdock_cheaper(R, it['xy'], robots, S, tc, taken)
            if direct_slot is not None:
                moving, column, it['direct'] = 'to_outbound', 'outbound', True
        reserved = it['target'] if it.get('recovery_outbound') else None
        if reserved is not None:
            slots = [reserved]
        elif direct_slot is not None:
            slots = [direct_slot]
        else:
            slots = [s for s in S['slots'][column] if s not in taken]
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
        at_pickup = it.get('pickup_robot') == name
        if (goal is None and not at_pickup) or drop is None:
            R.msg = f"{it['label']}: no free spot {'around it' if goal is None else 'at ' + column}"
            continue
        taken.add(slot)
        it.update(state=moving, robot=name, target=slot)
        it.setdefault('who', []).append(name)
        eta_s = R.travel_time(it['xy'])                # before the job is set (start-up cost depends on it)
        if at_pickup:
            R.goal = R.path = None
        else:
            R.set_goal(goal)
        until = now + (math.inf if R.confirm == 'button' else R.load_s) if at_pickup else 0.0
        R.job = {'item': it, 'label': it['label'], 'phase': 'loading' if at_pickup else 'to_item',
                 'drop': drop, 'until': until,
                 'from': it['slot']}                 # pick-up slot (None = inbound area), for the worker screen
        for key in ('retry_after', 'recovery_outbound', 'preferred_robot', 'pickup_robot'):
            it.pop(key, None)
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
    if S['flow'] != 'crossdock' or j is None or j['phase'] not in ('loading', 'to_drop') or R.pose is None:
        return
    it = j['item']
    if it['state'] != 'to_storage':
        return
    test = S.get('crossdock_test')
    if test:
        if (S['paused'] or R.manual or len(S['items']) < 2 or it is not S['items'][1]
                or j['phase'] != 'to_drop' or R.path is None):
            return
        start = j.setdefault('test_departure', R.pose[:2])
        if not test.get('order') and math.dist(start, R.pose[:2]) < .10:
            return
        if not test.get('order'):
            test['order'] = {'label': it['label'], 'robot': R.name,
                             'rack': slot_name(S, it['target']), 'outbound': None}
    elif now - it['t_in'] < tc['store_wait_s']:
        return
    taken = {s for o in S['items'] if o['state'] != 'gone' and o is not it for s in (o['slot'], o['target']) if s}
    if test:
        candidates = sorted((s for s in S['slots']['outbound'] if s not in taken),
                            key=lambda s: math.dist(R.pose[:2], s))
    else:
        slot = xdock_cheaper(R, R.pose[:2], robots or [R], S, tc, taken)
        candidates = [] if slot is None else [slot]
    all_slots = S['slots']['storage'] + S['slots']['outbound']
    for slot in candidates:
        drop = standoff((*slot, tc['slot_block_m']), R.pose[:2], R.infl, omap, R.r['radius_m'], tc['gap_m'],
                        all_slots, R.r['radius_m'] + 0.1)
        if drop is not None:
            break
    else:
        return
    it.update(state='to_outbound', target=slot, direct=True, converted=True)
    j['drop'] = drop
    if j['phase'] == 'to_drop':
        R.set_goal(drop)
    R.msg = f"cross-dock: {it['label']} -> outbound"
    if test:
        test['order']['outbound'] = slot_name(S, slot)


def advance_job(R, now, S=None, simulation=None, robots=()):
    """Called when the robot reaches its goal."""
    j = R.job
    if j is None:
        return
    if (j['phase'] == 'to_item' and simulation is not None and S is not None
            and simulation.report_swap_at_pickup(R, robots or [R], S, now)):
        return
    if simulation is not None and S is not None:
        if j['phase'] == 'to_item' and simulation.report_relocation_at_pickup(R, S, now):
            return
        if j['phase'] == 'to_drop' and simulation.report_blocked_drop(R, S, now):
            return
    if (j['phase'] == 'to_item' and simulation is not None and S is not None
            and simulation.absent_at_pickup(j['label'])):
        report_missing(R, S, now)
        return
    wait = math.inf if R.confirm == 'button' else R.load_s
    if j['phase'] in ('to_item', 'to_drop'):
        j['phase'] = 'loading' if j['phase'] == 'to_item' else 'unloading'
        j['until'], j['ok'] = now + wait, None
        verb = 'LOAD' if j['phase'] == 'loading' else 'UNLOAD'
        R.msg = f"WAIT {verb} {j['label']}: " + ('press button (phone / l key)' if wait == math.inf else f'{wait:.0f} s')
    elif j['phase'] == 'to_home':
        R.job, R.msg = None, 'waiting at home'


def confirm_job(R, now):
    """Worker pressed [적재 완료]/[하역 완료] (phone, physical button or l key): green, then go after depart_s."""
    j = R.job
    if j is None or j['phase'] not in ('loading', 'unloading') or j.get('ok') is not None:
        return False
    j['ok'], j['until'] = now, min(j['until'], now + R.depart_s)
    j['item']['carried'] = j['phase'] == 'loading'   # on the robot now (off it again after unloading)
    R.msg = f"{'LOADED' if j['phase'] == 'loading' else 'UNLOADED'} {j['label']} -> go in {R.depart_s:.0f} s"
    return True


def slot_name(S, xy):
    for column, tag in (('storage', 'S'), ('outbound', 'O')):
        for k, s in enumerate(S['slots'][column]):
            if xy is not None and math.dist(s, xy) < 1e-6:
                return f'{tag}{k + 1}'
    return '입고장'


def hmi_rows(robots, S):
    """What the worker's phone shows for each robot (Korean is fine here: the browser draws it, not cv2)."""
    rows = []
    for R in robots:
        j, state, phase, text = R.job, 'idle', '', '대기 중'
        route = {'box': '', 'src': '', 'dst': '', 'at': ''}       # at = where the robot stands while waiting
        if j is not None and j['item'] is not None:
            it = j['item']
            outbound = it['state'] == 'to_outbound'
            src = ('보관 칸 ' if j.get('from') else '') + slot_name(S, j.get('from'))
            dst = ('출고 칸 ' if outbound else '보관 칸 ') + slot_name(S, it['target'])
            box = f"박스 {j['label']}"
            phase = ('보관' if j.get('from') else '입고') + (' → 출고' if outbound else ' → 보관')
            route = {'box': j['label'], 'src': src, 'dst': dst,
                     'at': src if j['phase'] in ('to_item', 'loading') else dst}
            if j['phase'] == 'to_item':
                state, text = 'moving', f'{src} → {box} 가지러 이동 중'
            elif j['phase'] == 'to_drop':
                state, text = 'moving', f'{box} 싣고 → {dst} 이동 중'
            elif j['phase'] in ('blocked_drop', 'relocated_pickup'):
                state, phase = 'reporting', '하역 칸 정리 대기' if j['phase'] == 'blocked_drop' else '픽업 위치 정정'
                text = phase
            elif j.get('ok') is not None:
                state, text = 'go', ('적재 확인!' if j['phase'] == 'loading' else '하역 확인!') + f' {R.depart_s:.0f}초 후 출발'
            elif j['phase'] == 'loading':
                state, text = 'wait_load', f'[{src}] {box} 로봇에 적재 후 버튼을 눌러 주세요'
            elif j['phase'] == 'unloading':
                state, text = 'wait_unload', f'[{dst}] {box} 내려놓은 뒤 버튼을 눌러 주세요'
        elif j is not None and j['phase'] == 'to_home':
            state, text = 'moving', '대기 위치로 복귀 중'
            route = {'box': '', 'src': '', 'dst': '대기 위치', 'at': ''}
        elif j is not None and j['phase'] == 'reconcile':
            state, text, phase = 'reporting', '물품 위치 불일치 보고됨 · 1초 후 재배정', '위치 정정'
        rows.append({'name': R.name, 'state': state, 'phase': phase, 'text': text, 'depart_s': R.depart_s,
                     'online': R.car is not None and R.car.connected, 'alert': robot_alert(R), **route})
    return rows


def robot_alert(R):
    """Something the worker must fix by hand, in plain words (empty = fine)."""
    if R.car is None:
        return '카메라가 로봇 태그를 아직 못 찾음'
    if not R.car.connected:
        return '로봇과 연결 끊김'
    if R.pose is None:
        return '위치를 잃음: 로봇 위 태그가 가려졌는지 확인'
    bat = R.car.status.get('battery_v')
    if bat is not None and bat < R.c['battery_warn_v']:
        return f'배터리 부족 ({bat:.1f} V)'
    if 'BLOCKED' in R.msg or 'NO PATH' in R.msg or 'rear blocked' in R.msg:
        return '길이 막힘: 로봇 앞 장애물을 치워 주세요'
    return ''


def hmi_items(robots, S, now):
    """Item list for the worker screen, newest first, plus the counts in the header."""
    jobs = {R.name: R.job for R in robots if R.job is not None and R.job['item'] is not None}
    out = []
    for it in reversed(S.get('items', [])):
        st = it['state']
        if st in ('gone', 'missing'):
            continue
        j = jobs.get(it['robot']) if it['robot'] else None
        where = slot_name(S, it['slot']) if it['slot'] else '입고장'
        to = slot_name(S, it['target']) if it['target'] else ''
        if st == 'inbound':
            stage, note = '입고', '로봇 배정 기다리는 중'
        elif st == 'stored':                         # same countdown as the camera screen (depends on --flow)
            ref = it['since'] if S['flow'] == 'store' else it['t_in']
            stage, note = '보관', f"출고까지 {max(0.0, S['store_wait_s'] - (now - ref)):.0f}초"
            if S.get('crossdock_test'):
                note = '랙에 보관 중'
        elif st == 'outbound':
            stage, note = '보관', '출고할 로봇 기다리는 중'
        elif st == 'shipped':
            stage, note = '출고', '트럭 기다리는 중'
        else:                                            # to_storage / to_outbound: a robot is on it
            stage = '입고' if st == 'to_storage' or it.get('direct') else '보관'
            phase = j['phase'] if j else ''
            note = {'to_item': f"{it['robot']} 오는 중", 'loading': f"{it['robot']}에 적재 기다리는 중",
                    'to_drop': f"{it['robot']}가 운반 중", 'unloading': f"{to}에 하역 기다리는 중"}.get(phase, '')
            if it.get('direct'):
                note += ' (직접 출고)'
            if phase in ('to_drop', 'unloading'):
                stage, where = '이동', it['robot']
        out.append({'label': it['label'], 'stage': stage, 'where': where, 'to': to, 'note': note,
                    'new': now - it.get('t_in', -99) < 4.0})
    items = S.get('items', [])
    counts = {'in': sum(i['state'] in ('inbound', 'to_storage') for i in items),
              'stored': sum(i['state'] in ('stored', 'outbound', 'to_outbound') for i in items),
              'out': sum(i['state'] == 'shipped' for i in items),
              'gone': sum(i['state'] == 'gone' for i in items),
              'missing': sum(i['state'] == 'missing' for i in items)}
    return out, counts


def hmi_state(robots, S, now):
    items, counts = hmi_items(robots, S, now)
    warehouse = warehouse_state(robots, S)
    taken = {s for it in S.get('items', []) if it['state'] != 'gone' for s in (it['slot'], it['target']) if s}
    scan = S.get('last_scan')
    test = S.get('crossdock_test')
    demo = None
    if test:
        registered = S.get('items', [])[:2]
        demo = {'boxes': [{'label': it['label'], 'state': it['state'], 'carried': bool(it.get('carried')),
                           'slot': slot_name(S, it['slot']) if it['slot'] else None}
                          for it in registered],
                'order': dict(test['order']) if test.get('order') else None}
    return {'robots': hmi_rows(robots, S), 'items': items, 'counts': counts, 'paused': S['paused'],
            'scanning': S.get('scan_at') is not None,
            'scan': None if scan is None or now - scan[0] > 6 else scan[1],
            'outbound_full': all(s in taken for s in S['slots']['outbound']),
            'storage_full': all(s in taken for s in S['slots']['storage']),
            'missing_reports': warehouse['reports'],
            'misplacement_reports': warehouse['misplacements'],
            'position_reports': warehouse['position_reports'],
            'crossdock_test': demo,
            'warehouse': warehouse}


def job_tick(R, now, S=None, simulation=None, omap=None, tc=None):
    """After the loading pause head for the target slot; after the unloading pause the box counts as there."""
    j = R.job
    if j is None or now < j['until']:
        return
    if j['phase'] == 'reconcile':
        R.job = None
    elif j['phase'] == 'relocated_pickup':
        if S['paused'] or R.pose is None or R.manual:
            return
        it = j['item']
        radius = max(it['r'], tc['slot_block_m']) if it['slot'] else it['r']
        slots = S['slots']['storage'] + S['slots']['outbound']
        goal = standoff((*it['xy'], radius), R.pose[:2], R.infl, omap, R.r['radius_m'],
                        tc['gap_m'], slots, R.r['radius_m'] + 0.1)
        if goal is not None:
            R.set_goal(goal)
            j['phase'] = 'to_item'
    elif j['phase'] == 'blocked_drop':
        if S['paused'] or R.pose is None or R.manual:
            return
        j['until'] = now + 1
        if simulation.blocked_drop(S, j['item']['target']) is None:
            R.set_goal(j['drop'])
            j.update(phase='to_drop', until=0)
    elif j['phase'] == 'loading':
        j['item']['slot'] = None                     # picked up: its old slot is empty now (no longer blocked)
        j['item']['carried'] = True                  # timer mode: the box counts as loaded when the wait ends
        R.set_goal(j['drop'])
        j['phase'], R.msg = 'to_drop', f"carrying {j['label']} -> {j['item']['state'][3:]}"
    elif j['phase'] == 'unloading':
        it = j['item']                               # the person now moves the box into the target slot
        it.update(state='stored' if it['state'] == 'to_storage' else 'shipped', xy=it['target'], carried=False,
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
    items = [it for it in S.get('items', []) if it['state'] not in ('gone', 'missing')]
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
        if it['state'] == 'stored' and S.get('crossdock_test'):
            label = f"{it['label']} stored (demo)"
        elif it['state'] == 'stored':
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
    lines = [f"fps {fps:.1f}  selected [{active + 1}] {R.name}  {'PAUSED (space)' if paused else ''}  {S.get('task_msg', '')}"
             + (f"  HMI {S['hmi_url']}" if S.get('hmi_url') else ''),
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
        if o.pose is not None and o.job is not None and o.job['phase'] in ('loading', 'unloading'):
            ok = o.job.get('ok') is not None          # yellow blinking = waiting for the worker, green = confirmed
            if ok or int(S['now'] * 2.5) % 2 == 0:
                cv2.circle(img, P(o.pose[:2]), 34, (0, 220, 0) if ok else (0, 210, 255), 5, cv2.LINE_AA)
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
    ap.add_argument('--test', action='store_true', help='compare rack storage and an outbound order released in transit')
    ap.add_argument('--policy', choices=['eta', 'random'], help='task assignment (default: config tasks.policy)')
    ap.add_argument('--flow', choices=['store', 'order', 'crossdock'],
                    help='store: ship store_wait_s after storing | order: an order is released store_wait_s after '
                         'arrival, stored boxes ship then | crossdock: like order + dynamic direct outbound '
                         '(skip storage when the order is already there, redirect in transit) (default: config tasks.flow)')
    ap.add_argument('--confirm', choices=['timer', 'button'],
                    help='timer: leave load_s after arriving | button: wait for the worker\'s [적재/하역 완료] '
                         '(phone page, gpio_button.py or l key) (default: config tasks.confirm)')
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding='utf-8'))
    if a.confirm:
        cfg['tasks']['confirm'] = a.confirm
    if not os.path.exists(cfg['calib_file']):
        sys.exit('no calibration: run  python calib.py  first')
    cal = calib.load(cfg['calib_file'])
    cc = cfg['camera']

    robots, cam, last, hmi = [], None, None, None
    tcfg = cfg['tasks']
    S = dict(active=0, paused=False, now=0.0, store_wait_s=tcfg['store_wait_s'],
             slots={'storage': slot_grid(tcfg['storage']), 'outbound': slot_grid(tcfg['outbound'])},
             policy=a.policy or tcfg['policy'], rng=random.Random(tcfg['random_seed']),
             flow=a.flow or tcfg.get('flow', 'store'))
    if a.test:
        S.update(flow='crossdock', crossdock_test={'order': None})
        print('Cross-dock demo: place two inbound boxes and press t or use the worker page to register them.')

    def on_mouse(ev, u, v, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            robots[S['active']].set_goal(cal.pix2floor([(u, v)])[0])

    try:
        robots = [Robot(r, cfg, cal, a.sim, COLORS[i % 4]) for i, r in enumerate(cfg['robots'])]
        for g in a.goal:
            name, xy = g.split(':')
            next(R for R in robots if R.name == name).set_goal(tuple(map(float, xy.split(','))))
        if tcfg.get('hmi_port'):
            hmi = HMI(tcfg['hmi_port'])
            S['hmi_url'] = hmi.urls()[0]
            print('worker HMI (open on the phone / tablet):', '  '.join(hmi.urls()),
                  ' | one robot full screen: add ?robot=' + robots[0].name)
            print('warehouse WMS:', '  '.join(url + 'warehouse' for url in hmi.urls()))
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
            if hmi is not None:
                for name in hmi.confirms():
                    confirm_job(next(o for o in robots if o.name == name), now)
                for do in hmi.actions():
                    if do == 'scan' and S.get('scan_at') is None:
                        # wait a moment: the worker who just put the box down is still in the camera view
                        S['scan_at'], S['task_msg'] = now + tcfg.get('scan_delay_s', 2.0), 'HMI: scanning inbound...'
                    elif do == 'ship':
                        truck_left(S)
                    elif do == 'pause':
                        S['paused'] = not S['paused']
                    elif do == 'disappear':
                        hmi.simulation.disappear(robots, S)
                    elif do == 'swap':
                        hmi.simulation.swap(robots, S)
                    elif do == 'leave_behind':
                        hmi.simulation.leave_behind(S)
                    elif do == 'relocate':
                        hmi.simulation.relocate(robots, S, tcfg.get('inbound_area') or tcfg['area'])
            if S.get('scan_at') is not None and now >= S['scan_at']:
                S['scan_at'] = None
                scan_now(robots, omap, cfg, S, color, cal)
            for R in live:
                crossdock_convert(R, omap, S, cfg['tasks'], now, live)
                handle_events(R, omap, now)
                job_tick(R, now, S, hmi.simulation if hmi is not None else None, omap, tcfg)
                update_plan(R, omap, cfg['planner'], now)
                R.learn_speed(now)
                R.last_cmd = control(R, robots, omap, S['paused'], now, S,
                                     hmi.simulation if hmi is not None else None)
                R.car.set(*R.last_cmd)

            record_metrics(robots, S)
            if hmi is not None:
                hmi.publish(hmi_state(robots, S, now))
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
                    truck_left(S)
                elif k in (ord('l'), 13):              # worker confirms load / unload of the selected car
                    confirm_job(R, now)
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
        if hmi is not None:
            hmi.close()
        if cam is not None:
            cam.stop()
        if a.snapshot and last is not None:
            cv2.imwrite(a.snapshot, last)
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()

"""Simulated physical inventory, observed when a robot reaches a pickup or drop."""
import math
import threading


class WarehouseSimulation:
    def __init__(self):
        self._absent = set()
        self._positions = {}
        self._partners = {}
        self._relocated = {}
        self._left_behind = {}
        self._lock = threading.Lock()

    def snapshot(self):
        with self._lock:
            return {'hidden': sorted(self._absent),
                    'positions': {label: list(xy) for label, xy in self._positions.items()},
                    'left_behind': [{'label': item['label'], 'slot': list(slot)}
                                    for slot, item in self._left_behind.items()]}

    def leave_behind(self, state):
        """Free one outbound slot in WES while retaining the simulated physical box."""
        with self._lock:
            for item in state.get('items', []):
                if item['state'] == 'shipped' and item['slot'] is not None:
                    slot = tuple(item['slot'])
                    if slot in state['slots']['outbound'] and slot not in self._left_behind:
                        self._left_behind[slot] = item
                        item.update(state='gone', slot=None)
                        return item['label']
        return None

    def relocate(self, robots, state, area):
        """Move one eligible box to a vacant position on its source line."""
        items = [item for item in state.get('items', []) if item['state'] not in ('gone', 'missing')]
        picking = {r.job['label'] for r in robots if r.job and r.job['phase'] == 'to_item'}
        reserved = {tuple(item['target']) for item in items if item['target'] is not None}
        with self._lock:
            occupied = [(self._positions.get(item['label'], item['xy']), item['r'])
                        for item in items if not item.get('carried') and item['label'] not in self._absent]
            for item in items:
                label = item['label']
                if (label in self._positions or label in self._absent or item.get('carried')
                        or item.get('pickup_robot')):
                    continue
                moving = label in picking
                rack = item['slot'] is not None and tuple(item['slot']) in state['slots']['storage']
                if rack and (moving or item['state'] in ('stored', 'outbound')):
                    candidates = state['slots']['storage']
                elif item['slot'] is None and (moving or item['state'] == 'inbound'):
                    x, y = item['xy']
                    step = max(.25, 2 * item['r'] + .05)
                    candidates = [(x + direction * step * n, y)
                                  for n in range(1, int((area[1] - area[0]) / step) + 1)
                                  for direction in (1, -1)
                                  if area[0] <= x + direction * step * n <= area[1]]
                    occupied_slots = state['slots']['storage'] + state['slots']['outbound']
                    candidates = [p for p in candidates if all(math.dist(p, s) >= .25 for s in occupied_slots)]
                else:
                    continue
                for xy in candidates:
                    if tuple(xy) not in reserved and all(
                            math.dist(xy, p) >= item['r'] + radius + .05 for p, radius in occupied):
                        self._positions[label] = tuple(xy)
                        self._relocated[label] = tuple(xy) if rack else None
                        return label
        return None

    def report_relocation_at_pickup(self, robot, state, now):
        item = robot.job['item']
        label = item['label']
        with self._lock:
            if label not in self._relocated:
                return False
            xy = self._positions.pop(label)
            slot = self._relocated.pop(label)
        item.update(xy=xy, slot=slot)
        robot.job.update(phase='relocated_pickup', until=now + 1, ok=None, **{'from': slot})
        robot.msg = f'{label}: moved within source line; pickup redirected'
        self._report(state, robot, now, xy,
                     f"{robot.name}: 물품 {label}이 같은 라인의 다른 위치에서 발견됨 → 위치 정정")
        return True

    def blocked_drop(self, state, slot):
        """On arrival reveal the retained box, or check a rack slot occupied by a move."""
        with self._lock:
            leftover = self._left_behind.pop(slot, None)
            if leftover is not None:
                leftover.update(state='shipped', slot=slot, xy=slot)
                return leftover['label']
            for item in state.get('items', []):
                if item['state'] in ('gone', 'missing') or item.get('carried'):
                    continue
                physical_slot = self._relocated.get(item['label'], item['slot'])
                if physical_slot == slot:
                    return item['label']
        return None

    def report_blocked_drop(self, robot, state, now):
        item = robot.job['item']
        slot = item['target']
        blocker = self.blocked_drop(state, slot)
        if blocker is None:
            return False
        robot.job.update(phase='blocked_drop', until=now + 1, ok=None)
        robot.msg = f'{item["label"]}: drop blocked by {blocker}'
        line = '출고' if slot in state['slots']['outbound'] else '보관'
        self._report(state, robot, now, slot,
                     f"{robot.name}: 물품 {item['label']} 하역 위치에 {blocker}이 남아 있음 → {line} 칸 정리 대기")
        return True

    @staticmethod
    def _report(state, robot, now, xy, message):
        reports = state.setdefault('position_reports', [])
        reports.append({'id': len(reports) + 1, 'robot': robot.name, 'time': float(now),
                        'xy': list(xy), 'message': message})

    def swap(self, robots, state):
        """Exchange two physical identities per source line without editing WES records."""
        picking = {r.job['label'] for r in robots if r.job and r.job['phase'] == 'to_item'}
        busy = {r.job['label'] for r in robots if r.job and r.job.get('item') is not None
                and r.job['phase'] in ('loading', 'to_drop', 'unloading')}
        groups = {'inbound': [], 'storage': []}
        with self._lock:
            for item in state.get('items', []):
                label = item['label']
                if (label in self._absent or label in self._positions or label in busy
                        or item.get('carried')):
                    continue
                if item['state'] == 'inbound' or (label in picking and item['slot'] is None):
                    groups['inbound'].append(item)
                elif item['slot'] is not None and item['state'] in ('stored', 'outbound', 'to_outbound'):
                    if tuple(item['slot']) in state['slots']['storage']:
                        groups['storage'].append(item)
            pairs = []
            for group in groups.values():
                if len(group) < 2:
                    continue
                a, b = group[:2]
                self._positions[a['label']] = tuple(b['xy'])
                self._positions[b['label']] = tuple(a['xy'])
                self._partners[a['label']] = b['label']
                self._partners[b['label']] = a['label']
                pairs.append([a['label'], b['label']])
            return pairs

    def report_swap_at_pickup(self, robot, robots, state, now):
        """A pickup observation reconciles the pair; the local robot gets the actual box."""
        expected = robot.job['label']
        with self._lock:
            actual = self._partners.get(expected)
            if actual is None:
                return False
            items = {item['label']: item for item in state['items']}
            a, b = items[expected], items[actual]
            old_slots = {expected: a['slot'], actual: b['slot']}
            old_owner = b['robot']
            for item in (a, b):
                label = item['label']
                previous_state = item['state']
                item['xy'] = self._positions.pop(label)
                item['slot'] = old_slots[actual if label == expected else expected]
                self._partners.pop(label)
                # Preserve a box's own outbound reservation, never the other box's target.
                if item['state'] != 'to_outbound':
                    item['target'] = None
                item.update(state='outbound', robot=None, carried=False,
                            retry_after=now + 1.0, recovery_outbound=True)
                if item['slot'] is None:
                    item['direct'] = True
                    item['converted'] = previous_state == 'to_storage' or bool(item.get('converted'))
            b['preferred_robot'] = robot.name
            b['pickup_robot'] = robot.name
            if old_owner and old_owner != robot.name:
                a['preferred_robot'] = old_owner
            for other in robots:
                if (other.job and other.job['phase'] == 'to_item'
                        and other.job.get('label') in (expected, actual)):
                    other.goal = other.path = None
                    other.replan = False
                    other.job = {'item': None, 'label': '', 'phase': 'reconcile',
                                 'drop': None, 'until': now + 1.0}
                    other.msg = 'position mismatch reported; reassigning in 1 s'
            reports = state.setdefault('misplacement_reports', [])
            reports.append({'id': len(reports) + 1, 'robot': robot.name,
                            'label': expected, 'actual': actual, 'time': float(now),
                            'xy': list(b['xy']),
                            'message': f'{robot.name}: 예상 물품 {expected} 대신 {actual} 발견 → 위치 정정 / 1초 후 현장 로봇에 재배정'})
            return True

    def disappear(self, robots, state):
        # Already assigned inbound boxes remain eligible until pickup arrival.
        approaching = {r.job['label'] for r in robots
                       if r.job and r.job['phase'] == 'to_item' and r.job.get('from') is None}
        with self._lock:
            for item in state.get('items', []):
                eligible = item['state'] == 'inbound' or (
                    item['state'] in ('to_storage', 'to_outbound') and item['label'] in approaching)
                if (eligible and not item.get('carried') and item['label'] not in self._absent
                        and item['label'] not in self._positions):
                    self._absent.add(item['label'])
                    return item['label']
        return None

    def absent_at_pickup(self, label):
        with self._lock:
            return label in self._absent


def report_missing(robot, state, now):
    """A robot's arrival report is the first write to the WES inventory."""
    item = robot.job['item']
    report = {'id': len(state.setdefault('missing_reports', [])) + 1,
              'label': item['label'], 'robot': robot.name, 'time': float(now),
              'xy': [float(v) for v in item['xy']],
              'message': f"{robot.name}: 물품 {item['label']} 픽업 위치 도착 → 물품 없음 보고 / 분실 처리"}
    state['missing_reports'].append(report)
    item.update(state='missing', robot=None, slot=None, target=None, carried=False,
                missing_at=now, missing_by=robot.name)
    robot.set_goal(robot.home)
    robot.job = {'item': None, 'label': '', 'phase': 'to_home', 'drop': None, 'until': 0.0}
    robot.msg = f"MISSING {item['label']}: reported, going home"
    state['task_msg'] = robot.msg

import ast
import copy
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from collections import defaultdict

from warehouse_simulation import WarehouseSimulation, report_missing
from warehouse_state import warehouse_state


def main_functions(**overrides):
    tree = ast.parse(Path('main.py').read_text(encoding='utf-8'))
    names = {'dispatch', 'is_free', 'advance_job', 'hmi_items', 'control', 'job_tick',
             'crossdock_convert', 'slot_name'}
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    scope = dict(math=math, report_missing=report_missing,
                 QUEUED={'inbound': ('to_storage', 'storage'), 'outbound': ('to_outbound', 'outbound')},
                 assign=lambda *_: {'B2': 0}, standoff=lambda item, *_: item[:2])
    scope.update(overrides)
    exec(compile(ast.Module(body=functions, type_ignores=[]), 'main.py', 'exec'), scope)
    return scope


class MissingItemTests(unittest.TestCase):
    def setUp(self):
        self.simulation = WarehouseSimulation()
        self.item = dict(label='A', xy=(.5, .5), r=.08, state='inbound', robot=None,
                         slot=None, target=None, since=0, t_in=0)
        self.state = dict(items=[self.item], slots={'storage': [(1.6, .45)],
                          'outbound': [(2.8, .45)]}, flow='store', policy='eta',
                          paused=False, store_wait_s=10)
        self.robot = SimpleNamespace(name='B2', pose=(.2, .2, 0), infl=True, manual=False,
                                     job=None, r={'radius_m': .12}, home=(.2, .2),
                                     goal=None, path=None, msg='', confirm='timer', load_s=3)
        self.robot.set_goal = lambda xy: setattr(self.robot, 'goal', xy)
        self.robot.travel_time = lambda xy: 1
        self.fn = main_functions()

    def dispatch(self):
        self.fn['dispatch']([self.robot], None,
                            {'store_wait_s': 10, 'slot_block_m': .15, 'gap_m': .08},
                            self.state, 1)

    def test_hidden_item_is_assigned_normally_then_reported_only_at_arrival(self):
        before = copy.deepcopy(self.state)
        snapshot = warehouse_state([self.robot], self.state)
        self.assertEqual(self.simulation.disappear([self.robot], self.state), 'A')
        self.assertEqual(self.state, before)
        self.assertEqual(warehouse_state([self.robot], self.state), snapshot)
        self.dispatch()
        self.assertEqual(self.robot.job['phase'], 'to_item')
        self.assertEqual(self.item['state'], 'to_storage')
        self.assertEqual(self.item['target'], (1.6, .45))
        self.assertNotIn('missing_reports', self.state)
        self.fn['advance_job'](self.robot, 5, self.state, self.simulation)
        self.assertEqual(self.item['state'], 'missing')
        self.assertIsNone(self.item['target'])
        self.assertIsNone(self.item['robot'])
        self.assertFalse(self.item['carried'])
        self.assertEqual(self.robot.job['phase'], 'to_home')
        self.assertEqual(self.robot.goal, self.robot.home)
        report = warehouse_state([self.robot], self.state)['reports'][0]
        self.assertEqual((report['robot'], report['label'], report['time']), ('B2', 'A', 5))
        self.assertEqual(warehouse_state([self.robot], self.state)['items'], [])
        self.fn['advance_job'](self.robot, 8, self.state, self.simulation)
        self.assertEqual(len(self.state['missing_reports']), 1)
        self.assertIsNone(self.robot.job)
        _, counts = self.fn['hmi_items']([self.robot], self.state, 8)
        self.assertEqual(counts['missing'], 1)
        self.assertEqual(counts['gone'], 0)
        self.assertEqual(counts['in'], 0)

    def test_assigned_inbound_can_disappear_before_arrival(self):
        self.dispatch()
        before = copy.deepcopy(self.state)
        self.assertEqual(self.simulation.disappear([self.robot], self.state), 'A')
        self.assertEqual(self.state, before)
        self.assertIsNone(self.simulation.disappear([self.robot], self.state))

    def test_pickup_started_or_stored_items_cannot_disappear(self):
        self.dispatch()
        self.fn['advance_job'](self.robot, 5, self.state, self.simulation)
        self.assertEqual(self.robot.job['phase'], 'loading')
        self.assertIsNone(self.simulation.disappear([self.robot], self.state))
        self.item['state'] = 'stored'
        self.assertIsNone(self.simulation.disappear([self.robot], self.state))

    def test_normal_pickup_still_loads_in_button_mode(self):
        self.robot.confirm = 'button'
        self.dispatch()
        self.fn['advance_job'](self.robot, 5, self.state, self.simulation)
        self.assertEqual(self.robot.job['phase'], 'loading')
        self.assertEqual(self.robot.job['until'], math.inf)
        self.assertNotIn('missing_reports', self.state)

    def test_control_reports_at_goal_and_does_not_report_while_paused(self):
        self.dispatch()
        self.simulation.disappear([self.robot], self.state)
        self.robot.c = {}
        self.robot.path = [(0, 0)]
        self.robot.raw = defaultdict(bool)
        self.robot.f = SimpleNamespace(step=lambda *_: (0, 0, None, True))
        omap = SimpleNamespace(to_cell=lambda points: [tuple(p) for p in points], inside=lambda _: True)
        control = self.fn['control']
        self.assertEqual(control(self.robot, [self.robot], omap, True, 3,
                                 self.state, self.simulation), (0, 0))
        self.assertNotIn('missing_reports', self.state)
        self.assertEqual(control(self.robot, [self.robot], omap, False, 4,
                                 self.state, self.simulation), (0, 0))
        self.assertEqual(self.item['state'], 'missing')
        self.assertEqual(self.robot.goal, self.robot.home)


if __name__ == '__main__':
    unittest.main()

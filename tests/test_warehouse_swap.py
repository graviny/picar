import copy
import math
from types import SimpleNamespace
import unittest

from test_warehouse_missing import main_functions
from warehouse_simulation import WarehouseSimulation
from warehouse_state import warehouse_state


class SwapTests(unittest.TestCase):
    def setUp(self):
        self.sim = WarehouseSimulation()
        self.items = [dict(label=label, xy=(x, .4), r=.08, state='inbound', robot=None,
                           slot=None, target=None, since=0, t_in=0)
                      for label, x in [('A', .5), ('B', .9), ('C', 1.2), ('D', 1.6)]]
        self.state = dict(items=self.items, slots={'storage': [(1.6, .5), (1.6, 1.2)],
                                                  'outbound': [(2.8, .5), (2.8, 1.2)]},
                          flow='store', policy='eta', paused=False, store_wait_s=10)
        self.robots = [self.robot('R1'), self.robot('R2')]
        self.fn = main_functions(assign=lambda free, cand, *_: dict(zip(free, range(len(cand)))))
        self.tc = {'store_wait_s': 10, 'slot_block_m': .15, 'gap_m': .08}

    def robot(self, name):
        r = SimpleNamespace(name=name, pose=(.3, .4, 0), infl=True, manual=False,
                            job=None, r={'radius_m': .12}, home=(.2, .2),
                            goal=None, path=None, msg='', confirm='timer', load_s=3)
        r.set_goal = lambda xy: setattr(r, 'goal', xy)
        r.travel_time = lambda xy: 1
        return r

    def assign_job(self, robot, item, target):
        item.update(robot=robot.name, state='to_outbound', target=target)
        robot.job = dict(item=item, label=item['label'], phase='to_item',
                         drop=target, until=0, **{'from': item['slot']})
        robot.goal = item['xy']

    def dispatch(self, now):
        self.fn['dispatch'](self.robots, None, self.tc, self.state, now)

    def test_swaps_each_line_separately_without_telling_wes(self):
        for item, slot in zip(self.items[2:], self.state['slots']['storage']):
            item.update(xy=slot, slot=slot, state='stored')
        before = copy.deepcopy(self.state)
        snapshot = warehouse_state(self.robots, self.state)
        self.assertEqual(self.sim.swap(self.robots, self.state), [['A', 'B'], ['C', 'D']])
        self.assertEqual(self.state, before)
        self.assertEqual(warehouse_state(self.robots, self.state), snapshot)
        physical = self.sim.snapshot()['positions']
        self.assertEqual(physical['A'], list(self.items[1]['xy']))
        self.assertEqual(physical['C'], list(self.items[3]['xy']))
        self.assertEqual(self.sim.swap(self.robots, self.state), [])

    def test_one_item_per_line_does_not_swap_across_lines(self):
        self.state['items'] = [self.items[0], self.items[2]]
        self.items[2].update(state='stored', slot=(1.6, .5), xy=(1.6, .5))
        self.assertEqual(self.sim.swap(self.robots, self.state), [])

    def test_at_arrival_report_wait_one_second_then_local_robot_takes_actual_box(self):
        self.state['items'] = self.items[:2]
        a, b = self.items[:2]
        r1, r2 = self.robots
        target_a, target_b = self.state['slots']['outbound']
        self.assign_job(r1, a, target_a)
        self.assign_job(r2, b, target_b)
        original_a, original_b = a['xy'], b['xy']
        self.sim.swap(self.robots, self.state)
        self.assertNotIn('misplacement_reports', self.state)
        self.fn['advance_job'](r1, 10, self.state, self.sim, self.robots)
        self.assertEqual((a['xy'], b['xy']), (original_b, original_a))
        self.assertEqual(self.state['misplacement_reports'][0]['actual'], 'B')
        for robot in self.robots:
            self.assertEqual(robot.job['phase'], 'reconcile')
            self.assertIsNone(robot.goal)
            self.fn['job_tick'](robot, 10.999)
        self.dispatch(10.999)
        self.assertEqual(r1.job['phase'], 'reconcile')
        self.assertEqual(r2.job['phase'], 'reconcile')
        for robot in self.robots:
            self.fn['job_tick'](robot, 11)
        self.dispatch(11)
        self.assertIs(r1.job['item'], b)
        self.assertEqual(r1.job['phase'], 'loading')
        self.assertIsNone(r1.goal)  # Already at the actual box: no extra pickup journey.
        self.assertIs(r2.job['item'], a)
        self.assertEqual(a['target'], target_a)
        self.assertEqual(b['target'], target_b)
        self.assertEqual(self.sim.snapshot()['positions'], {})
        self.fn['job_tick'](r1, 14)
        self.assertEqual(r1.goal, target_b)
        self.assertEqual(r1.job['phase'], 'to_drop')
        self.assertTrue(b['carried'])

    def test_rack_reconciliation_updates_slots_and_keeps_button_confirmation(self):
        self.state['items'] = self.items[:2]
        a, b = self.items[:2]
        for item, slot in zip((a, b), self.state['slots']['storage']):
            item.update(xy=slot, slot=slot, state='stored')
        self.robots[0].confirm = 'button'
        self.assign_job(self.robots[0], a, self.state['slots']['outbound'][0])
        self.sim.swap(self.robots, self.state)
        self.fn['advance_job'](self.robots[0], 10, self.state, self.sim, self.robots)
        self.assertEqual(a['slot'], self.state['slots']['storage'][1])
        self.assertEqual(b['slot'], self.state['slots']['storage'][0])
        self.fn['job_tick'](self.robots[0], 11)
        self.dispatch(11)
        self.assertIs(self.robots[0].job['item'], b)
        self.assertEqual(self.robots[0].job['phase'], 'loading')
        self.assertEqual(self.robots[0].job['until'], math.inf)
        self.assertNotEqual(a['target'], b['target'])

    def test_loaded_and_missing_items_are_not_swapped(self):
        self.state['items'] = self.items[:2]
        self.items[1]['carried'] = True
        self.assertEqual(self.sim.swap(self.robots, self.state), [])

    def test_departed_box_blocks_unloading_until_slot_is_cleared(self):
        a, b = self.items[:2]
        slot = self.state['slots']['outbound'][0]
        a.update(state='shipped', xy=slot, slot=slot)
        self.assertEqual(self.sim.leave_behind(self.state), 'A')
        self.assertEqual(a['state'], 'gone')
        self.assertIsNone(a['slot'])
        self.assertNotIn('position_reports', self.state)
        robot = self.robots[0]
        self.assign_job(robot, b, slot)
        robot.job['phase'] = 'to_drop'
        b['carried'] = True
        self.fn['advance_job'](robot, 10, self.state, self.sim, self.robots)
        self.assertEqual(robot.job['phase'], 'blocked_drop')
        self.assertEqual((a['state'], a['slot']), ('shipped', slot))
        self.assertTrue(b['carried'])
        self.fn['job_tick'](robot, 11, self.state, self.sim)
        self.assertEqual(len(self.state['position_reports']), 1)
        self.assertEqual(robot.job['phase'], 'blocked_drop')
        a.update(state='gone', slot=None)
        self.fn['job_tick'](robot, 12, self.state, self.sim)
        self.fn['advance_job'](robot, 13, self.state, self.sim, self.robots)
        self.assertEqual(robot.job['phase'], 'unloading')

    def test_relocation_is_hidden_until_arrival_then_updates_pickup(self):
        a = self.items[0]
        self.state['items'] = [a]
        robot = self.robots[0]
        target = self.state['slots']['outbound'][0]
        self.assign_job(robot, a, target)
        original = a['xy']
        self.assertEqual(self.sim.relocate(self.robots, self.state, (0, 3, 0, 2)), 'A')
        self.assertEqual(a['xy'], original)
        self.assertNotIn('position_reports', self.state)
        self.fn['advance_job'](robot, 10, self.state, self.sim, self.robots)
        self.assertNotEqual(a['xy'], original)
        self.assertEqual(a['xy'][1], original[1])
        self.assertEqual(robot.job['phase'], 'relocated_pickup')
        self.assertEqual(a['target'], target)
        self.fn['job_tick'](robot, 11, self.state, self.sim, None, self.tc)
        self.assertEqual(robot.goal, a['xy'])
        self.fn['advance_job'](robot, 12, self.state, self.sim, self.robots)
        self.assertEqual(robot.job['phase'], 'loading')
        self.assertEqual(len(self.state['position_reports']), 1)

    def test_rack_box_moves_to_empty_slot_in_same_rack(self):
        a = self.items[0]
        self.state['items'] = [a]
        old, new = self.state['slots']['storage']
        a.update(state='stored', slot=old, xy=old)
        self.assertEqual(self.sim.relocate(self.robots, self.state, (0, 3, 0, 2)), 'A')
        self.assertEqual(self.sim.snapshot()['positions']['A'], list(new))
        self.assertEqual(a['slot'], old)
        robot = self.robots[0]
        self.assign_job(robot, a, self.state['slots']['outbound'][0])
        self.fn['advance_job'](robot, 10, self.state, self.sim, self.robots)
        self.assertEqual(a['slot'], new)

    def test_crossdock_demo_releases_only_second_order_in_transit(self):
        first, second = self.items[:2]
        r1, r2 = self.robots
        self.state.update(items=[first, second], flow='crossdock', crossdock_test={'order': None})
        self.dispatch(100)
        self.assertIs(r1.job['item'], first)
        self.assertIsNone(r2.job)
        r1.job['phase'] = 'unloading'
        self.fn['job_tick'](r1, 110)
        convert = self.fn['crossdock_convert']
        self.dispatch(111)
        self.assertEqual(first['state'], 'stored')
        carrier = next(robot for robot in self.robots if robot.job and robot.job['item'] is second)
        self.assertEqual(second['state'], 'to_storage')
        rack = second['target']
        carrier.path = [(0, 0)]
        carrier.job['phase'] = 'loading'
        convert(carrier, None, self.state, self.tc, 112, self.robots)
        self.assertIsNone(self.state['crossdock_test']['order'])
        carrier.job['phase'] = 'to_drop'
        convert(carrier, None, self.state, self.tc, 113, self.robots)
        self.assertEqual(second['target'], rack)
        carrier.pose = (.45, .4, 0)
        convert(carrier, None, self.state, self.tc, 114, self.robots)
        self.assertEqual(second['state'], 'to_outbound')
        self.assertTrue(second['converted'])
        self.assertIn(second['target'], self.state['slots']['outbound'])
        self.assertEqual(second['target'], carrier.goal)
        self.assertEqual(self.state['crossdock_test']['order']['rack'], self.fn['slot_name'](self.state, rack))
        self.assertEqual(first['state'], 'stored')
        self.items[1]['carried'] = False
        self.sim.disappear(self.robots, self.state)
        self.assertEqual(self.sim.swap(self.robots, self.state), [])

    def test_unassigned_inbound_actual_box_is_sent_directly_to_free_outbound(self):
        self.state['items'] = self.items[:2]
        a, b = self.items[:2]
        a.update(state='to_storage', robot='R1', target=self.state['slots']['storage'][0])
        r1 = self.robots[0]
        r1.job = dict(item=a, label='A', phase='to_item', drop=a['target'], until=0, **{'from': None})
        self.sim.swap(self.robots, self.state)
        self.fn['advance_job'](r1, 10, self.state, self.sim, self.robots)
        self.fn['job_tick'](r1, 11)
        self.dispatch(11)
        self.assertIs(r1.job['item'], b)
        self.assertEqual(b['state'], 'to_outbound')
        self.assertIn(b['target'], self.state['slots']['outbound'])
        self.assertTrue(b['direct'])
        self.assertTrue(a['converted'])
        self.assertNotEqual(a['target'], b['target'])

    def test_full_outbound_waits_without_picking_up_or_losing_preference(self):
        self.state['items'] = self.items[:2]
        r1 = self.robots[0]
        a, b = self.items[:2]
        self.assign_job(r1, a, self.state['slots']['outbound'][0])
        # The other outbound slot is physically occupied.
        occupied = dict(self.items[2], state='shipped', slot=self.state['slots']['outbound'][1])
        self.state['items'].append(occupied)
        self.sim.swap(self.robots, self.state)
        self.fn['advance_job'](r1, 10, self.state, self.sim, self.robots)
        self.fn['job_tick'](r1, 11)
        self.dispatch(11)
        self.assertIsNone(r1.job)
        self.assertEqual(b['preferred_robot'], 'R1')
        self.assertFalse(b.get('carried'))
        self.assertIsNone(b['target'])
        occupied.update(state='gone', slot=None)
        self.dispatch(12)
        self.assertIs(r1.job['item'], b)
        self.assertEqual(r1.job['phase'], 'loading')

    def test_delivered_rack_items_can_swap_while_previous_robot_returns_home(self):
        self.state['items'] = self.items[:2]
        for item, slot in zip(self.items[:2], self.state['slots']['storage']):
            item.update(xy=slot, slot=slot, state='stored')
        self.robots[0].job = dict(item=self.items[0], label='A', phase='to_home')
        self.assertEqual(self.sim.swap(self.robots, self.state), [['A', 'B']])


if __name__ == '__main__':
    unittest.main()

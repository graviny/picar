"""Hardware-free checks for the WMS snapshot and existing HMI HTTP contract."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from hmi import HMI
from warehouse_state import warehouse_state


ROOT = Path(__file__).resolve().parents[1]


class WarehouseTests(unittest.TestCase):
    def setUp(self):
        self.state = dict(slots={'storage': [(1.6, .45)], 'outbound': [(2.8, .45)]},
                          flow='crossdock', policy='eta', paused=False, items=[])

    def test_snapshot_is_detached_and_filters_departed_items(self):
        item = dict(label='A', xy=[.2, .4], slot=None, target=[2.8, .45],
                    robot='B2', state='to_outbound', carried=True, direct=True, converted=True)
        self.state['items'] = [item, {**item, 'label': 'B', 'state': 'gone'}]
        robot = SimpleNamespace(name='B2', pose=[.3, .4, 0], goal=[2.6, .45],
                                path=[[.3, .4], [2.6, .45]], msg='moving')
        snapshot = warehouse_state([robot], self.state)
        self.assertEqual(json.loads(json.dumps(snapshot)), snapshot)
        self.assertEqual([i['label'] for i in snapshot['items']], ['A'])
        self.assertTrue(snapshot['items'][0]['carried'])
        self.assertTrue(snapshot['items'][0]['converted'])
        item['target'][0] = 99
        robot.path[0][0] = 99
        self.assertEqual(snapshot['items'][0]['target'], [2.8, .45])
        self.assertEqual(snapshot['robots'][0]['path'][0], [.3, .4])

    def test_missing_pose_path_and_initial_inventory(self):
        robot = SimpleNamespace(name='VAC', pose=None, goal=None, path=None, msg='')
        data = warehouse_state([robot], self.state)
        self.assertIsNone(data['robots'][0]['pose'])
        self.assertEqual(data['robots'][0]['path'], [])
        self.assertEqual(data['items'], [])

    def test_main_publishes_warehouse_alongside_worker_fields(self):
        # Load only the state builder: importing main requires the physical camera SDK.
        tree = ast.parse((ROOT / 'main.py').read_text(encoding='utf-8'))
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'hmi_state')
        scope = dict(warehouse_state=warehouse_state, hmi_rows=lambda *_: [],
                     hmi_items=lambda *_: ([], {'in': 0}))
        exec(compile(ast.Module(body=[fn], type_ignores=[]), 'main.py', 'exec'), scope)
        data = scope['hmi_state']([], self.state, 0)
        self.assertEqual(data['warehouse'], warehouse_state([], self.state))
        self.assertEqual(data['robots'], [])
        self.assertEqual(data['counts'], {'in': 0})
        self.assertFalse(data['storage_full'])
        self.assertEqual(data['missing_reports'], [])
        self.state['missing_reports'] = [dict(id=1, label='A', robot='B2', time=5,
                                              xy=[.5, .5], message='missing')]
        data = scope['hmi_state']([], self.state, 6)
        self.assertEqual(data['missing_reports'][0]['label'], 'A')
        self.assertEqual(data['missing_reports'], data['warehouse']['reports'])
        self.state['misplacement_reports'] = [dict(id=1,label='A',actual='B',robot='B2',
                                                   time=10,xy=[.5,.5],message='swapped')]
        data = scope['hmi_state']([], self.state, 10)
        self.assertEqual(data['misplacement_reports'][0]['actual'], 'B')
        self.assertEqual(data['misplacement_reports'], data['warehouse']['misplacements'])

    def test_http_routes_and_worker_actions(self):
        hmi = HMI(port=0, host='127.0.0.1')
        self.addCleanup(hmi.close)
        base = f'http://127.0.0.1:{hmi.port}'
        data = {'robots': [{'name': 'B2', 'state': 'wait_load'}],
                'warehouse': warehouse_state([], self.state)}
        hmi.publish(data)
        for path in ('/warehouse', '/warehouse/'):
            with urlopen(base + path, timeout=3) as response:
                self.assertIn('text/html', response.headers['Content-Type'])
                self.assertIn('재고 및 이벤트', response.read().decode('utf-8'))
        with urlopen(base + '/?robot=B2', timeout=3) as response:
            self.assertIn('/warehouse', response.read().decode('utf-8'))
        with urlopen(base + '/state', timeout=3) as response:
            self.assertEqual(json.load(response), data)
        for path in ('/confirm?robot=B2', '/action?do=scan'):
            with urlopen(Request(base + path, method='POST'), timeout=3) as response:
                self.assertTrue(json.load(response)['ok'])
        self.assertEqual(hmi.confirms(), ['B2'])
        self.assertEqual(hmi.actions(), ['scan'])
        with urlopen(Request(base + '/simulation/disappear', method='POST'), timeout=3) as response:
            self.assertEqual(response.status, 202)
        self.assertEqual(hmi.actions(), ['disappear'])
        with urlopen(base + '/simulation/state', timeout=3) as response:
            self.assertEqual(json.load(response), {'hidden': [], 'positions': {}, 'left_behind': []})
        with urlopen(Request(base + '/simulation/swap', method='POST'), timeout=3) as response:
            self.assertEqual(response.status, 202)
        self.assertEqual(hmi.actions(), ['swap'])
        with urlopen(base + '/state', timeout=3) as response:
            self.assertEqual(json.load(response), data)  # Injection never edits the published WES.
        with self.assertRaises(HTTPError) as err:
            urlopen(base + '/missing', timeout=3)
        self.assertEqual(err.exception.code, 404)


if __name__ == '__main__':
    unittest.main()

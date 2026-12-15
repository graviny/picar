import asyncio
import json
import queue
import threading
import time
import websockets

from controller import sim_step


class PicarClient:
    """WebSocket client in its own asyncio thread. Main thread just calls set()/stop().
    Sends the latest cmd at cmd_hz; if set() goes stale (main loop hung) it sends speed 0.
    fmt 'speed_steer' -> {"speed","steer"}; 'left_right' -> {"left": speed-steer, "right": speed+steer}."""

    def __init__(self, url, hz, fmt='speed_steer'):
        self.url, self.dt, self.fmt = url, 1 / hz, fmt
        self.cmd, self.cmd_t = (0, 0), 0.0
        self.status, self.events, self.rtt, self.err = {}, queue.Queue(), None, ''
        self.ws, self.loop, self.running = None, asyncio.new_event_loop(), True
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        asyncio.run_coroutine_threadsafe(self._run(), self.loop)

    @property
    def connected(self):
        return self.ws is not None

    def set(self, speed, steer):
        self.cmd, self.cmd_t = (speed, steer), time.time()

    async def _run(self):
        while self.running:
            try:
                async with websockets.connect(self.url, open_timeout=3, ping_interval=None) as ws:
                    self.ws, self.err = ws, ''
                    tasks = [asyncio.create_task(self._send(ws)), asyncio.create_task(self._recv(ws))]
                    done, pend = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
                    for t in pend:
                        t.cancel()
                    for t in done:
                        t.result()
            except Exception as e:
                self.err = f'{type(e).__name__}: {e}'
            self.ws = None
            if self.running:
                await asyncio.sleep(1.0)

    async def _send(self, ws):
        seq, last_ping = 0, 0.0
        while True:
            sp, st = self.cmd if time.time() - self.cmd_t < 0.3 else (0, 0)
            seq += 1
            m = {'left': sp - st, 'right': sp + st} if self.fmt == 'left_right' else {'speed': sp, 'steer': st}
            await ws.send(json.dumps({'type': 'cmd', **m, 'seq': seq}))
            if time.time() - last_ping > 1.0:
                last_ping = time.time()
                await ws.send(json.dumps({'type': 'ping', 't': time.monotonic()}))
            await asyncio.sleep(self.dt)

    async def _recv(self, ws):
        async for raw in ws:
            m = json.loads(raw)
            if m.get('type') == 'status':
                self.status = m
            elif m.get('type') == 'event':
                self.events.put(m)
            elif m.get('type') == 'pong':
                self.rtt = time.monotonic() - m['t']

    def stop(self):
        self.set(0, 0)
        ws = self.ws
        if ws is not None:
            try:
                asyncio.run_coroutine_threadsafe(ws.send(json.dumps({'type': 'stop'})), self.loop).result(1.0)
            except Exception:
                pass

    def close(self):
        self.stop()
        self.running = False
        ws = self.ws
        if ws is not None:
            try:
                asyncio.run_coroutine_threadsafe(ws.close(), self.loop).result(1.0)
            except Exception:
                pass


class VacuumClient:
    """Xiaomi vacuum (miIO) behind the same interface as PicarClient.
    Reuses vacuum_control's MotionWorker: its own I/O thread, manual-mode entry (~5 s),
    0.5 s moves every 0.3 s, and halt() with stop confirmation whenever we send (0, 0).
    speed % -> m/s (100 % = max_mps), steer -> rotation deg/s (+ = counter-clockwise)."""

    def __init__(self, ip, token, max_mps, turn_sign=1):
        import os
        import sys
        here = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vacuum_control')
        if here not in sys.path:
            sys.path.insert(0, here)
        from navigation_io import MotionWorker, NativeMiio

        class Miio(NativeMiio):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                # upstream waits 0.4 s per reply; on this Wi-Fi replies were measured timing out at
                # that, which faults the worker. 0.8 s still fits the 0.3 s move / 0.5 s duration cycle.
                self.device._protocol._timeout = 0.8

            def start(self):
                # upstream polls only ~1.2 s; measured entry is ~0.9 s, so a busy loop or Wi-Fi
                # hiccup tripped "수동 모드 진입을 확인하지 못했습니다". Wait 4 s, resend once.
                for _ in range(2):
                    self._call(self.device.manual_start)
                    t0 = time.monotonic()
                    while time.monotonic() - t0 < 4.0:
                        if self._status(retry_on_timeout=True).state_code == 7:
                            return
                        time.sleep(0.2)
                raise RuntimeError('manual mode not entered (8 s)')

        self.max_mps, self.cmd = max_mps, (0, 0)
        self.events, self.rtt, self.status = queue.Queue(), None, {}
        self._new_worker = lambda: MotionWorker(lambda: Miio(ip, token, turn_sign))
        self.worker = self._new_worker()
        self.worker.start_thread()

    def rearm(self):
        """After a fault MotionWorker refuses to move until restarted: start a fresh one."""
        if self.worker.fault:
            self.worker.close()
            self.worker = self._new_worker()
            self.worker.start_thread()

    @property
    def connected(self):
        return not self.worker.fault

    @property
    def err(self):
        return self.worker.fault

    @property
    def ready(self):
        """False while entering manual mode (~5 s) -- not 'stuck', just not driving yet."""
        w = self.worker
        return w.active and w.clock() >= w.next_move_at

    def set(self, speed, steer):
        v = max(-self.max_mps, min(self.max_mps, speed / 100 * self.max_mps))
        rot = int(round(max(-30, min(30, steer))))
        self.cmd = (speed, steer)
        self.worker.submit(v, rot, time.monotonic(), enabled=bool(v or rot), stop_reason='노트북 정지')
        w = self.worker                              # its status text is Korean; cv2 can't draw it
        state = 'FAULT (click a new goal to retry)' if w.fault else 'driving' if self.ready else 'starting(5s)' if w.active else 'idle'
        self.status = {'state': state, 'speed': f'{v:.3f}m/s', 'steer': f'{rot}dps'}

    def stop(self):
        self.set(0, 0)

    def close(self):
        self.worker.close()                          # halts the vacuum (rc_move 0, rc_end, pause)


class SimCar:
    """Same interface as PicarClient; integrates a bicycle model instead of talking to the car.
    main.py uses .pose in place of the tag pose."""

    def __init__(self, r, mps_at_100, pose):
        self.r, self.mps, self.pose, self.t = r, r.get('sim_mps_at_100', mps_at_100), pose, time.time()
        self.cmd, self.status, self.events, self.rtt, self.err, self.connected = (0, 0), {}, queue.Queue(), 0.0, '', True

    def set(self, speed, steer):
        now = time.time()
        self.pose = sim_step(self.pose, *self.cmd, now - self.t, self.r, self.mps)
        self.t, self.cmd = now, (speed, steer)
        self.status = {'state': 'normal' if speed else 'idle', 'dist_cm': None, 'speed': speed, 'steer': steer,
                       'battery_v': 8.0}

    def stop(self):
        self.set(0, 0)

    def close(self):
        self.stop()

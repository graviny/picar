"""Physical [적재/하역 완료] button + LEDs on a robot's Raspberry Pi. Runs next to the car server, doesn't touch it:
it only talks to the laptop's HMI (hmi.py) over HTTP.

  yellow LED blinking = robot arrived, waiting for the worker to load / unload
  press button        = same as the phone button -> green LED on, robot leaves after depart_delay_s
  blue LED (optional) = driving

Wiring (BCM numbers, change with the flags): button GPIO 17 <-> GND (internal pull-up),
yellow LED GPIO 27, green LED GPIO 22, optional blue GPIO 23, each LED through a 220-330 ohm resistor to GND.

  python3 gpio_button.py --hmi http://100.x.y.z:8080 --robot B2
  pip install gpiozero   (preinstalled on Raspberry Pi OS)"""
import argparse
import json
import time
import urllib.request


def get_state(base, robot, timeout=1.0):
    with urllib.request.urlopen(base.rstrip('/') + '/state', timeout=timeout) as r:
        data = json.loads(r.read().decode('utf-8'))
    rows = data['robots'] if isinstance(data, dict) else data
    return next((row['state'] for row in rows if row['name'] == robot), None)


def press(base, robot, timeout=1.0):
    req = urllib.request.Request(f"{base.rstrip('/')}/confirm?robot={robot}", data=b'', method='POST')
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8')).get('ok', False)


_blinking = set()                                    # LEDs currently blinking (gpiozero objects take no new attrs)


def show(state, yellow, green, blue):
    """Set the LEDs for one HMI state (idempotent: only changes what differs, so blinking keeps its phase)."""
    if state in ('wait_load', 'wait_unload'):
        if id(yellow) not in _blinking:
            yellow.blink(on_time=0.4, off_time=0.4)
            _blinking.add(id(yellow))
    else:
        yellow.off()
        _blinking.discard(id(yellow))
    green.value = state == 'go'
    if blue is not None:
        blue.value = state == 'moving'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hmi', required=True, help='laptop HMI address, e.g. http://100.64.0.5:8080')
    ap.add_argument('--robot', required=True, help='robot name in config.yaml (B2, 4WD, ...)')
    ap.add_argument('--button', type=int, default=17)
    ap.add_argument('--yellow', type=int, default=27)
    ap.add_argument('--green', type=int, default=22)
    ap.add_argument('--blue', type=int, default=0, help='0 = no blue LED')
    a = ap.parse_args()

    from gpiozero import LED, Button
    btn = Button(a.button, pull_up=True, bounce_time=0.05)
    yellow, green = LED(a.yellow), LED(a.green)
    blue = LED(a.blue) if a.blue else None

    def on_press():
        try:
            ok = press(a.hmi, a.robot)
        except OSError as e:
            ok = False
            print('press failed:', e)
        if ok:
            show('go', yellow, green, blue)          # instant feedback, the next poll confirms it
        print('pressed ->', 'accepted' if ok else 'ignored (robot not waiting)')

    btn.when_pressed = on_press
    print(f'{a.robot}: button GPIO{a.button}, LEDs Y{a.yellow} G{a.green}' + (f' B{a.blue}' if blue else '') + f' -> {a.hmi}')
    offline = 0
    while True:
        try:
            show(get_state(a.hmi, a.robot), yellow, green, blue)
            offline = 0
        except OSError:
            offline += 1
            if offline == 3:                         # laptop unreachable: all off so nobody trusts a stale light
                show(None, yellow, green, blue)
                print('HMI unreachable, retrying...')
        time.sleep(0.2)


if __name__ == '__main__':
    main()

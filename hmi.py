"""Worker HMI: a phone / tablet web page that shows each robot's state and a big [적재 완료] / [하역 완료] button.
Runs in a background thread inside main.py (stdlib only, no extra install).

  GET  /              all robots on one page (worker's phone)
  GET  /?robot=B2     one robot full screen (tablet mounted on that robot)
  GET  /state         JSON the page polls every 0.3 s: {'robots': [...], 'items': [...], 'counts', ...}
  POST /confirm?robot=B2   = the load / unload button (a physical button on a Pi can call this too, see gpio_button.py)
  POST /action?do=scan     = [입고 등록]  (camera looks for new boxes, like a conveyor scanner)
  POST /action?do=ship     = [트럭 출발]  (outbound column emptied)
  POST /action?do=pause    = [전체 정지] / [다시 시작]

The main loop calls publish(state) every frame, confirms() and actions() to collect button presses."""
import json
import queue
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse


class HMI:
    def __init__(self, port=8080, host='0.0.0.0'):
        self._data, self._lock, self._q, self._act = {'robots': []}, threading.Lock(), queue.Queue(), queue.Queue()
        hmi = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):               # keep the console clean
                pass

            def _send(self, code, body, ctype):
                data = body.encode('utf-8')
                self.send_response(code)
                self.send_header('Content-Type', ctype)
                self.send_header('Content-Length', str(len(data)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                u = urlparse(self.path)
                if u.path == '/state':
                    with hmi._lock:
                        self._send(200, json.dumps(hmi._data, ensure_ascii=False), 'application/json; charset=utf-8')
                elif u.path == '/':
                    self._send(200, PAGE, 'text/html; charset=utf-8')
                else:
                    self._send(404, 'not found', 'text/plain')

            def do_POST(self):
                u = urlparse(self.path)
                if u.path == '/action':
                    do = parse_qs(u.query).get('do', [''])[0]
                    ok = do in ('scan', 'ship', 'pause')
                    if ok:
                        hmi._act.put(do)
                    return self._send(200 if ok else 400, json.dumps({'ok': ok}), 'application/json')
                name = parse_qs(u.query).get('robot', [''])[0]
                if u.path != '/confirm' or not name:
                    return self._send(400, '{"ok": false}', 'application/json')
                with hmi._lock:
                    row = next((r for r in hmi._data['robots'] if r['name'] == name), None)
                ok = row is not None and row['state'] in ('wait_load', 'wait_unload')
                if ok:
                    hmi._q.put(name)
                self._send(200, json.dumps({'ok': ok}), 'application/json')

        self.server = ThreadingHTTPServer((host, port), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def publish(self, data):
        with self._lock:
            self._data = data

    @staticmethod
    def _drain(q):
        out = []
        while not q.empty():
            out.append(q.get())
        return out

    def confirms(self):
        return self._drain(self._q)

    def actions(self):
        return self._drain(self._act)

    def urls(self):
        """Addresses a phone on the same Wi-Fi / Tailscale can open."""
        ips = set()
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(('8.8.8.8', 80))               # no packet is sent; just picks the outgoing interface
            ips.add(s.getsockname()[0])
            s.close()
        except OSError:
            pass
        try:
            ips.update(a[4][0] for a in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET))
        except OSError:
            pass
        ips.discard('127.0.0.1')
        return [f'http://{ip}:{self.port}/' for ip in sorted(ips)] or [f'http://localhost:{self.port}/']

    def close(self):
        self.server.shutdown()


PAGE = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="theme-color" content="#DFE0DB">
<title>작업자 화면</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/static/pretendard.min.css">
<style>
  :root {
    --floor:#DFE0DB;  --paper:#F7F7F4;  --ink:#151617;  --mute:#6B6E70;  --line:#C9CBC5;
    --safety:#FFC21A; --go:#1F9D57;     --move:#2C6BD1;
  }
  * { box-sizing:border-box; -webkit-tap-highlight-color:transparent; }
  html, body { margin:0; background:var(--floor); color:var(--ink); }
  body { font-family:Pretendard,-apple-system,"Apple SD Gothic Neo","Noto Sans KR",sans-serif;
         padding:max(14px, env(safe-area-inset-top)) 14px 24px; font-feature-settings:"tnum"; word-break:keep-all; }

  header { display:flex; align-items:baseline; justify-content:space-between; margin:4px 4px 14px; }
  header h1 { font-size:19px; font-weight:800; letter-spacing:-.02em; margin:0; }
  #conn { font-size:13px; color:var(--mute); display:flex; align-items:center; gap:6px; }
  #conn::before { content:""; width:8px; height:8px; border-radius:50%; background:var(--go); }
  #conn.lost { color:#B3261E; } #conn.lost::before { background:#B3261E; }

  /* the robot that needs a hand: floor-marking tape + shipping-label route */
  .task { background:var(--safety); border-radius:6px; overflow:hidden; margin-bottom:14px;
          box-shadow:0 1px 0 rgba(0,0,0,.08); }
  .tape { height:14px; background:repeating-linear-gradient(-45deg, var(--ink) 0 12px, var(--safety) 12px 24px);
          background-size:34px 14px; animation:tape 1.2s linear infinite; }
  @keyframes tape { to { background-position:34px 0; } }
  .task-body { padding:18px 18px 18px; }
  .who { display:flex; justify-content:space-between; align-items:baseline; font-size:15px; font-weight:600; }
  .who b { font-size:22px; font-weight:800; letter-spacing:-.01em; }
  .where { font-size:clamp(40px, 13vw, 64px); font-weight:900; letter-spacing:-.04em; line-height:1; margin:18px 0 6px; }
  .route { font-size:15px; font-weight:600; opacity:.75; }
  .ask { font-size:22px; font-weight:700; line-height:1.35; margin:18px 0 20px; letter-spacing:-.01em; }
  .ask em { font-style:normal; display:inline-block; background:var(--ink); color:var(--safety);
            padding:0 8px; border-radius:4px; margin-right:2px; }
  .press { position:relative; display:block; width:100%; height:96px; border:0; border-radius:6px; overflow:hidden;
           background:var(--ink); color:var(--safety); font:inherit; font-size:30px; font-weight:800; letter-spacing:-.01em;
           cursor:pointer; }
  .press:active { transform:scale(.985); }
  .press:focus-visible { outline:4px solid var(--ink); outline-offset:4px; }

  .task.go { background:var(--go); color:#fff; }
  .task.go .tape { background:#fff; opacity:.25; animation:none; }
  .task.go .ask em { background:#fff; color:var(--go); }
  .task.go .press { background:#fff; color:var(--go); cursor:default; }
  .task.go .press i { position:absolute; left:0; bottom:0; height:6px; background:var(--go);
                      animation:fill var(--t) linear forwards; }
  @keyframes fill { from { width:0 } to { width:100% } }

  /* everyone else: one quiet line each */
  .rows { background:var(--paper); border-radius:6px; }
  .row { display:grid; grid-template-columns:64px 1fr auto; align-items:center; gap:10px;
         padding:14px 16px; border-top:1px solid var(--line); }
  .row:first-child { border-top:0; }
  .row b { font-size:17px; font-weight:800; }
  .row .r { font-size:15px; color:var(--mute); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .row .r strong { color:var(--ink); font-weight:700; }
  .st { font-size:13px; font-weight:700; padding:4px 9px; border-radius:4px; white-space:nowrap; }
  .st.moving { background:#E3ECFA; color:var(--move); }
  .st.idle { background:#ECEDEA; color:var(--mute); }
  .st.off { background:#F6E3E1; color:#B3261E; }
  .idle-note { margin:6px 4px 16px; font-size:15px; color:var(--mute); line-height:1.4; }
  .none { padding:22px 16px; color:var(--mute); font-size:15px; }

  /* tablet mounted on one robot (?robot=B2): the whole screen is that robot */
  body.solo { padding:0; min-height:100vh; }
  body.solo header, body.solo .rows-wrap { display:none; }
  body.solo .task { margin:0; border-radius:0; min-height:100vh; display:flex; flex-direction:column; }
  body.solo .task-body { flex:1; display:flex; flex-direction:column; padding:28px; }
  body.solo .where { font-size:clamp(64px, 16vw, 140px); }
  body.solo .ask { font-size:clamp(24px, 4.4vw, 40px); flex:1; }
  body.solo .press { height:34vh; font-size:clamp(36px, 7vw, 64px); }
  body.solo .task.calm { background:var(--paper); }
  body.solo .task.calm .tape { background:var(--line); animation:none; }
  body.solo .task.calm .ask { color:var(--mute); }

  /* header controls */
  .hd-r { display:flex; align-items:center; gap:12px; }
  .stop { border:2px solid #B3261E; background:transparent; color:#B3261E; font:inherit; font-size:14px; font-weight:800;
          padding:7px 12px; border-radius:6px; cursor:pointer; }
  .paused-bar { display:none; background:#B3261E; color:#fff; border-radius:6px; padding:14px 16px; margin-bottom:14px;
                font-size:17px; font-weight:700; align-items:center; justify-content:space-between; gap:12px; }
  .paused-bar button { border:0; background:#fff; color:#B3261E; font:inherit; font-weight:800; font-size:15px;
                       padding:10px 14px; border-radius:6px; cursor:pointer; }
  body.paused .paused-bar { display:flex; }
  body.paused .stop { visibility:hidden; }
  .alert { grid-column:1 / -1; font-size:14px; font-weight:700; color:#B3261E; margin-top:-4px; }

  /* inbound / stock: the scanner side of the warehouse */
  .stock { margin-top:22px; }
  .stock h2 { font-size:17px; font-weight:800; margin:0 4px 10px; }
  .counts { display:grid; grid-template-columns:repeat(4, 1fr); background:var(--paper); border-radius:6px; margin-bottom:10px; }
  .counts div { padding:12px 8px 10px; text-align:center; border-left:1px solid var(--line); }
  .counts div:first-child { border-left:0; }
  .counts b { display:block; font-size:26px; font-weight:900; letter-spacing:-.03em; line-height:1.1; }
  .counts span { font-size:12px; color:var(--mute); font-weight:600; }
  .acts { display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-bottom:10px; }
  .act { height:64px; border:0; border-radius:6px; font:inherit; font-size:19px; font-weight:800; cursor:pointer;
         background:var(--ink); color:#fff; }
  .act.light { background:var(--paper); color:var(--ink); box-shadow:inset 0 0 0 2px var(--line); }
  .act.hot { background:var(--safety); color:var(--ink); box-shadow:none; }
  .act:disabled { opacity:.4; cursor:default; }
  .act:focus-visible, .stop:focus-visible { outline:3px solid var(--move); outline-offset:3px; }
  .note-line { font-size:14px; color:var(--mute); margin:0 4px 10px; min-height:1.2em; }
  .note-line.warn { color:#B3261E; font-weight:700; }
  .note-line.ok { color:var(--go); font-weight:700; }
  .items { background:var(--paper); border-radius:6px; }
  .it { display:grid; grid-template-columns:44px 52px 1fr; align-items:center; gap:10px; padding:11px 14px;
        border-top:1px solid var(--line); }
  .it:first-child { border-top:0; }
  .it .lb { font-size:20px; font-weight:900; text-align:center; background:var(--ink); color:#fff; border-radius:4px; padding:3px 0; }
  .it .sg { font-size:13px; font-weight:800; text-align:center; padding:4px 0; border-radius:4px; }
  .sg.s-입고 { background:#FFF1C2; color:#7A5A00; } .sg.s-이동 { background:#E3ECFA; color:var(--move); }
  .sg.s-보관 { background:#ECEDEA; color:#3E4143; } .sg.s-출고 { background:#DDF2E6; color:#17713F; }
  .it .tx { font-size:15px; line-height:1.3; min-width:0; }
  .it .tx strong { font-weight:800; }
  .it .tx small { display:block; color:var(--mute); font-size:13px; }
  .it.new { animation:scanned 1.6s ease-out; }
  @keyframes scanned { 0% { background:var(--safety); } 100% { background:transparent; } }
  body.solo .stock, body.solo .hd-r .stop { display:none; }

  @media (prefers-reduced-motion: reduce) { .tape { animation:none; } .task.go .press i { animation:none; width:100%; }
                                            .it.new { animation:none; } }
</style></head>
<body>
<header><h1>작업자 화면</h1><div class="hd-r"><span id="conn">연결 중</span>
  <button class="stop" data-do="pause">전체 정지</button></div></header>
<div class="paused-bar"><span>모든 로봇이 멈춰 있습니다</span><button data-do="pause">다시 시작</button></div>
<main id="tasks"></main>
<section class="rows-wrap"><div class="rows" id="rows"></div></section>
<section class="stock">
  <h2>물건 현황</h2>
  <div class="counts">
    <div><b id="c-in">0</b><span>입고</span></div><div><b id="c-st">0</b><span>보관</span></div>
    <div><b id="c-out">0</b><span>출고 대기</span></div><div><b id="c-gone">0</b><span>출고 완료</span></div>
  </div>
  <div class="acts">
    <button class="act" id="scan" data-do="scan">입고 등록</button>
    <button class="act light" id="ship" data-do="ship">트럭 출발</button>
  </div>
  <p class="note-line" id="note"></p>
  <div class="items" id="items"></div>
</section>
<script>
const solo = new URLSearchParams(location.search).get('robot');
if (solo) document.body.classList.add('solo');
const WAIT = s => s === 'wait_load' || s === 'wait_unload';
const esc = t => String(t ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
let prev = {}, sig = '', sigStock = '';

function chime() {                                   // a robot just started waiting (sound works after the first tap)
  try { const c = chime.c; if (c) { const o = c.createOscillator(), g = c.createGain();
        o.frequency.value = 880; g.gain.value = .15; o.connect(g); g.connect(c.destination); o.start(); o.stop(c.currentTime + .18); } } catch (e) {}
  if (navigator.vibrate) navigator.vibrate(200);
}
addEventListener('pointerdown', () => { try { chime.c = chime.c || new AudioContext(); chime.c.resume(); } catch (e) {} }, { once:true });

function task(r) {
  const load = r.state === 'wait_load' || (r.state === 'go' && r.at === r.src);
  const go = r.state === 'go';
  const ask = go ? (load ? '적재 확인됨. 곧 출발합니다' : '하역 확인됨. 곧 출발합니다')
           : load ? `박스 <em>${esc(r.box)}</em>를 로봇에 올린 뒤 눌러 주세요`
                  : `박스 <em>${esc(r.box)}</em>를 내려놓은 뒤 눌러 주세요`;
  return `<article class="task ${go ? 'go' : ''}">
    <div class="tape"></div>
    <div class="task-body">
      <div class="who"><b>${esc(r.name)}</b><span>${esc(r.phase)}</span></div>
      <div class="where">${esc(r.at)}</div>
      <div class="route">${load ? '다음 목적지 ' + esc(r.dst) : esc(r.src) + '에서 가져온 박스'}</div>
      <p class="ask">${ask}</p>
      <button class="press" data-robot="${esc(r.name)}" ${go ? 'disabled' : ''} style="--t:${r.depart_s || 1}s">
        ${go ? '출발합니다' : (load ? '적재 완료' : '하역 완료')}<i></i></button>
    </div></article>`;
}
function calm(r) {                                    // solo screen when this robot has nothing to ask
  const where = r.state === 'moving' ? r.dst : '대기';
  const ask = !r.online ? '로봇 위치를 찾는 중입니다'
            : r.state === 'moving' ? (r.box ? `박스 ${esc(r.box)} 싣고 이동 중` : '대기 위치로 돌아가는 중') : '다음 작업을 기다리고 있습니다';
  return `<article class="task calm"><div class="tape"></div><div class="task-body">
    <div class="who"><b>${esc(r.name)}</b><span>${esc(r.phase)}</span></div>
    <div class="where">${esc(where)}</div><p class="ask">${ask}</p></div></article>`;
}
function row(r) {
  const st = !r.online ? ['off', '오프라인'] : r.state === 'moving' ? ['moving', '이동 중'] : ['idle', '대기'];
  const what = r.state === 'moving' && r.box ? `박스 <strong>${esc(r.box)}</strong> → ${esc(r.dst)}`
             : r.state === 'moving' ? '대기 위치로' : '작업 없음';
  return `<div class="row"><b>${esc(r.name)}</b><span class="r">${what}</span><span class="st ${st[0]}">${st[1]}</span>`
       + (r.alert ? `<span class="alert">${esc(r.alert)}</span>` : '') + `</div>`;
}
let seen = null;                                      // item labels already shown (to flash only new ones)
function stock(d) {
  const c = d.counts || {};
  for (const [id, k] of [['c-in','in'],['c-st','stored'],['c-out','out'],['c-gone','gone']])
    document.getElementById(id).textContent = c[k] ?? 0;
  const scan = document.getElementById('scan'), ship = document.getElementById('ship'), note = document.getElementById('note');
  scan.disabled = d.scanning; scan.textContent = d.scanning ? '스캔 중' : '입고 등록';
  ship.disabled = !c.out; ship.className = 'act ' + (d.outbound_full ? 'hot' : 'light');
  let msg = '', cls = '';
  if (d.scanning) msg = '스캔 중입니다. 입고장에서 한 걸음 물러나 주세요';
  else if (d.scan && d.scan.length) { msg = `새 상자 ${d.scan.join(', ')} 등록됨`; cls = 'ok'; }
  else if (d.scan) { msg = '새 상자를 찾지 못했습니다. 입고장에 상자를 놓고 다시 눌러 주세요'; cls = 'warn'; }
  else if (d.outbound_full) { msg = '출고 칸이 가득 찼습니다. 상자를 치우고 트럭 출발을 눌러 주세요'; cls = 'warn'; }
  else if (d.storage_full) { msg = '보관 칸이 가득 찼습니다. 출고가 끝나면 다음 입고가 진행됩니다'; cls = 'warn'; }
  note.textContent = msg; note.className = 'note-line ' + cls;
  const items = d.items || [];
  const first = seen === null; seen = seen || new Set();
  document.getElementById('items').innerHTML = items.length ? items.map(i => {
      const fresh = !first && !seen.has(i.label);
      const place = i.stage === '이동' ? `${esc(i.where)} → ${esc(i.to)}` : esc(i.where);
      return `<div class="it${fresh ? ' new' : ''}"><span class="lb">${esc(i.label)}</span>
        <span class="sg s-${esc(i.stage)}">${esc(i.stage)}</span>
        <span class="tx"><strong>${place}</strong><small>${esc(i.note)}</small></span></div>`; }).join('')
    : '<div class="none">아직 들어온 상자가 없습니다. 입고장에 상자를 놓고 입고 등록을 눌러 주세요</div>';
  items.forEach(i => seen.add(i.label));
}
function render(d) {
  document.body.classList.toggle('paused', !!d.paused);
  let rows = d.robots || [];
  if (solo) rows = rows.filter(r => r.name === solo);
  const ss = JSON.stringify(d);
  if (!solo && ss !== sigStock) { sigStock = ss; stock(d); }
  const s = JSON.stringify(rows);
  if (s === sig) return;                              // robots redraw only on their own change (keeps the departure bar running)
  sig = s;
  const act = rows.filter(r => WAIT(r.state) || r.state === 'go');
  const rest = rows.filter(r => !act.includes(r));
  document.getElementById('tasks').innerHTML = solo && !act.length ? rest.map(calm).join('')
      : act.length ? act.map(task).join('') : '<p class="idle-note">지금 누를 버튼이 없습니다. 로봇이 도착하면 여기에 뜹니다.</p>';
  document.getElementById('rows').innerHTML = rest.length ? rest.map(row).join('')
      : '<div class="none">다른 로봇은 모두 작업 중입니다</div>';
  for (const r of rows) { if (WAIT(r.state) && !WAIT(prev[r.name])) chime(); prev[r.name] = r.state; }
}
document.addEventListener('click', async e => {
  const a = e.target.closest('[data-do]');
  if (a && !a.disabled) {
    a.disabled = true;
    try { await fetch('/action?do=' + a.dataset.do, { method:'POST' }); } catch (e) {}
    a.disabled = false; sigStock = ''; poll();
    return;
  }
  const b = e.target.closest('.press');
  if (!b || b.disabled) return;
  b.disabled = true;
  try { await fetch('/confirm?robot=' + encodeURIComponent(b.dataset.robot), { method:'POST' }); } catch (e) {}
  poll();
});
async function poll() {
  const c = document.getElementById('conn');
  try {
    render(await (await fetch('/state', { cache:'no-store' })).json());
    c.textContent = '연결됨'; c.className = '';
  } catch (e) { c.textContent = '노트북과 연결이 끊겼습니다'; c.className = 'lost'; }
}
setInterval(poll, 300); poll();
</script></body></html>
"""

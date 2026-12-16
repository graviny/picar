const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync('hmi.py', 'utf8');
const script = source.match(/<script>([\s\S]*?)<\/script>/)[1]
  .replace('setInterval(poll, 300); poll();', '');

function screen(robot = '') {
  const nodes = new Map();
  const get = id => {
    if (!nodes.has(id)) nodes.set(id, {hidden:true, innerHTML:'', textContent:'', className:''});
    return nodes.get(id);
  };
  const context = vm.createContext({URLSearchParams, location:{search:robot ? '?robot='+robot : ''},
    document:{getElementById:get, body:{classList:{add(){}, toggle(){}}}, addEventListener(){}},
    addEventListener(){}, navigator:{}, chimes:0});
  vm.runInContext(script, context);
  vm.runInContext('chime = () => chimes++', context);
  const render = data => {context.data=data;vm.runInContext('render(data)',context);};
  return {get, render, context};
}

const report = {id:1, time:5, label:'A', robot:'B2'};
for (const robot of ['', 'B2']) {
  const s = screen(robot);
  s.render({robots:[], missing_reports:[]});
  assert.equal(s.get('missing-banner').hidden, true);
  // Robot rows stay identical: a new report must still update the alert.
  s.render({robots:[], missing_reports:[report]});
  assert.equal(s.get('missing-banner').hidden, false);
  assert.match(s.get('missing-banner').innerHTML, /물품이 없어졌습니다/);
  assert.match(s.get('missing-banner').innerHTML, /B2.*<strong>A<\/strong>/);
  assert.equal(s.context.chimes, 1);
  s.render({robots:[], missing_reports:[report]});
  assert.equal(s.context.chimes, 1); // Polling doesn't repeat the sound.
  s.render({robots:[], missing_reports:[report, {...report,id:2,label:'<img src=x>',time:6}]});
  assert.match(s.get('missing-banner').innerHTML, /&lt;img src=x&gt;/);
  assert.equal(s.context.chimes, 2);
  s.render({robots:[], misplacement_reports:[{id:1,time:10,label:'A',actual:'B',robot:'B2'}]});
  assert.equal(s.get('misplacement-banner').hidden, false);
  assert.match(s.get('misplacement-banner').innerHTML, /물품 위치가 다릅니다/);
  assert.match(s.get('misplacement-banner').innerHTML, /A.*<strong>B<\/strong>/);
  assert.match(s.get('misplacement-banner').innerHTML, /1초/);
  assert.equal(s.context.chimes, 3);
  s.render({robots:[], misplacement_reports:[{id:1,time:10,label:'A',actual:'B',robot:'B2'}]});
  assert.equal(s.context.chimes, 3);
}
const other = screen('VAC');
other.render({robots:[], missing_reports:[report]});
assert.equal(other.get('missing-banner').hidden, true);
assert.equal(other.context.chimes, 0);
other.render({robots:[], misplacement_reports:[{id:1,time:10,label:'A',actual:'B',robot:'B2'}]});
assert.equal(other.get('misplacement-banner').hidden, true);
// A newly opened screen also shows reports already received by the server.
const reopened = screen();
reopened.render({robots:[], missing_reports:[report]});
assert.equal(reopened.get('missing-banner').hidden, false);
reopened.render({robots:[], position_reports:[{id:1,time:12,robot:'B2',message:'B2: 하역 위치에 E가 남아 있음'}]});
assert.match(reopened.get('position-banner').innerHTML, /하역 위치에 E/);
assert.equal(reopened.get('position-banner').hidden, false);
console.log('Worker missing-item alerts OK (all robots and single-robot screens)');

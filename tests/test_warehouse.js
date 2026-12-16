// Exercise the supplied page's live/demo rendering without a camera or robot.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
function element() {
  return {textContent:'', value:'', hidden:true, children:[], attrs:{}, style:{},
    insertAdjacentHTML() {},
    append(node) { this.children.push(node); },
    replaceChildren() { this.children=[]; },
    setAttribute(key, value) { this.attrs[key]=value; }};
}
const nodes = new Map();
const get = id => {if (!nodes.has(id)) nodes.set(id, element()); return nodes.get(id);};
get('mode').value='live'; get('fault').value='normal';
let fail=false, requests=0, physicallyHidden=[], positions={}, leftBehind=[];
const listeners={};
let warehouse = {slots:{storage:[[1.6,.45]],outbound:[[2.8,.45]]},
  flow:'crossdock',policy:'eta',paused:true,
  robots:[{name:'B2',pose:[-.3,-.2,0],path:[[-.3,-.2],[2.6,.45]]},
          {name:'VAC',pose:null,path:[]}],
  items:[{label:'A',xy:[-.2,.2],slot:null,target:[2.8,.45],robot:'B2',
          state:'to_outbound',carried:false,converted:true}]};
const context=vm.createContext({document:{getElementById:get,createElementNS:()=>element(),
  addEventListener:(event, handler)=>{listeners[event]=handler;}},
  AbortController, setTimeout:()=>0,clearTimeout:()=>{},
  fetch:async (url, options)=>{
    requests++;
    if(fail)throw Error('offline');
    if(url==='/simulation/disappear'){
      assert.equal(options.method,'POST');physicallyHidden=['A'];return {ok:true};
    }
    if(url==='/simulation/swap'){
      assert.equal(options.method,'POST');positions={C:[.8,.3],D:[.2,.3]};return {ok:true};
    }
    if(url==='/simulation/leave_behind'){
      assert.equal(options.method,'POST');leftBehind=[{label:'E',slot:[2.8,.45]}];return {ok:true};
    }
    if(url==='/simulation/relocate'){
      assert.equal(options.method,'POST');positions={C:[1.1,.3]};return {ok:true};
    }
    assert.equal(options.method,undefined);
    assert.ok(['/state','/simulation/state'].includes(url));
    return {ok:true,json:async()=>url==='/state'?{warehouse}:{hidden:physicallyHidden,positions,left_behind:leftBehind}};
  }});
const html=fs.readFileSync('warehouse.html','utf8');
const script=html.match(/<script>([\s\S]*?)<\/script>/)[1];
vm.runInContext(script.replace('update();poll();','update();'),context);
const run=code=>vm.runInContext(code,context);
(async()=>{
  await run('poll()');
  assert.equal(get('status').textContent,'LIVE');
  assert.match(get('summary').textContent,/crossdock.*전체 정지/);
  assert.ok(get('map').children.some(n=>n.attrs['stroke-dasharray']==='6 4'));
  assert.ok(get('map').children.some(n=>n.textContent==='A'));
  const key={key:'z',target:{tagName:'BODY'},preventDefault(){}};
  await listeners.keydown({...key,repeat:true});assert.equal(requests,2);
  await listeners.keydown(key);await run('poll()');
  assert.equal(warehouse.items[0].state,'to_outbound');
  assert.equal(warehouse.items[0].target[0],2.8);
  assert.ok(!get('map').children.some(n=>n.textContent==='A'));
  assert.equal(get('missing-alerts').textContent,'');
  assert.ok(get('map').children.some(n=>n.textContent==='예약 A'));
  assert.match(get('summary').textContent,/물품 1개/);
  warehouse.items.push({label:'C',xy:[.2,.3],slot:null,state:'inbound'},
                       {label:'D',xy:[.8,.3],slot:null,state:'inbound'});
  await run('poll()');
  const beforeC=get('map').children.find(n=>n.textContent==='C').attrs.x;
  await listeners.keydown({...key,key:'x'});await run('poll()');
  const afterC=get('map').children.find(n=>n.textContent==='C').attrs.x;
  assert.ok(afterC>beforeC);
  assert.equal(warehouse.items.find(i=>i.label==='C').xy[0],.2); // WES unaware.
  assert.equal(get('swap-alerts').textContent,'');
  await listeners.keydown({...key,key:'c'});await run('poll()');
  assert.ok(get('map').children.some(n=>n.textContent==='E'));
  await listeners.keydown({...key,key:'v'});await run('poll()');
  assert.ok(get('map').children.find(n=>n.textContent==='C').attrs.x>afterC);
  assert.equal(get('swap-alerts').textContent,'');
  const beforeDemo=requests;
  get('mode').value='demo';get('mode').onchange();
  assert.equal(get('controls').hidden,false);
  for(const fault of ['swap','missing','stale']) {
    get('fault').value=fault;get('fault').onchange();
    assert.match(get('detail').textContent,/가상 재고 불일치/);
    get('verify').onclick();assert.match(get('detail').textContent,/실제 복구 아님/);
  }
  await listeners.keydown(key);
  await listeners.keydown({...key,key:'x'});
  assert.equal(requests,beforeDemo); // Demo controls and Z send no commands.
  fail=true;await run('poll()');
  assert.equal(get('status').textContent,'가상 데모');
  get('mode').value='live';get('mode').onchange();
  assert.equal(get('controls').hidden,true);
  assert.match(get('status').textContent,/연결 없음/);
  fail=false;warehouse.items=[];warehouse.missing_count=1;
  warehouse.reports=[{label:'A',robot:'B2',message:'B2: 물품 A 없음 보고 / 분실 처리'}];
  warehouse.misplacements=[{id:1,time:10,label:'C',actual:'D',robot:'B2',message:'B2: 예상 C 대신 D 발견 / 1초 후 재배정'}];
  warehouse.position_reports=[{id:1,time:11,robot:'B2',message:'B2: 하역 위치에 E가 남아 있음'}];
  await run('poll()');
  assert.match(get('log').textContent,/분실 처리/);
  assert.match(get('missing-alerts').textContent,/B2.*물품 A.*분실/);
  assert.match(get('summary').textContent,/분실 1개/);
  assert.match(get('swap-alerts').textContent,/예상 C 대신 D.*1초/);
  assert.match(get('swap-alerts').textContent,/하역 위치에 E/);
  assert.match(get('log').textContent,/예상 C 대신 D/);
  for(let i=0;i<25;i++)run(`record('A', '${i}')`);
  run('update()');assert.equal(get('log').textContent.split('\n').length,20);
  console.log('Warehouse live/demo rendering OK');
})().catch(error=>{console.error(error);process.exitCode=1;});

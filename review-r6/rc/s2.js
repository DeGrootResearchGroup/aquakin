const L=require('./lib.js'),fs=require('fs');const cp=c=>{try{return require('child_process').execSync(c).toString()}catch(x){return 'none'}};
(async()=>{let h=await L.start(L.C+'/tpl/tank','s2');let {pg}=h;const body=async()=>(await pg.locator('body').innerText()).replace(/\s+/g,' ');
const setmu=async x=>{await h.tab('Model'); await pg.waitForFunction(()=>window.trame.state.get('model_draft').parameters.length>0); await pg.waitForTimeout(1000); const i=await pg.evaluate(()=>window.trame.state.get('model_draft').parameters.findIndex(p=>p.name==='muA')); const v=pg.locator('.ak-model').getByLabel('value',{exact:true}).nth(i); await v.fill(x); await v.press('Tab'); await h.idle(); return [await h.st('model_dirty'),await h.st('model_valid'),await h.st('model_errors')]};
try{
console.log('SIM base',await h.sim());
console.log('2 typed',await setmu('0.45')); console.log('2 SIM typed',await h.sim(),'dirty',await h.st('model_dirty'));
await h.tab('Model'); await pg.waitForTimeout(500); await pg.locator('.ak-model').getByRole('button',{name:'Apply',exact:true}).first().click(); await pg.waitForTimeout(3000); await pg.locator('.v-dialog').last().getByRole('button',{name:/^Save/}).click(); await h.idle(); console.log('2 SIM applied',await h.sim());
}catch(x){console.log('ERR',x.message.slice(0,500));await h.shot('err')}
try{ // 3
await pg.keyboard.press('Escape'); await h.unit('tank'); await pg.getByLabel('Volume *').first().fill('600'); await h.btn('Apply changes').click(); await h.idle();
await pg.locator('input[placeholder="path/to/flowsheet.yaml"]').fill(h.d+'/variant.yaml'); await h.btn('Save').click(); await h.idle(); 
await h.tab('Studies'); await pg.waitForTimeout(2500); let b=await body(); console.log('3 tab',b.slice(b.indexOf('STUDIES OF'),b.indexOf('Drag a unit')),(await h.st('studies')).map(s=>[s.name,s.state,s.flowsheet]));
await pg.getByRole('button',{name:'Run',exact:true}).first().click(); await pg.waitForTimeout(1500); console.log('3 question',(await h.st('study_confirm_open')) , await h.st('study_confirm_text')); await h.btn('Replace results').click(); await pg.waitForFunction(()=>!window.trame.state.get('studies')[0].running,null,{timeout:150000}); await pg.waitForTimeout(1500);
await pg.getByRole('button',{name:'Results',exact:true}).last().click(); await pg.waitForFunction(()=>window.trame.state.get('results_open')); await pg.waitForTimeout(700); console.log('3 results after Run on variant.yaml (V=600)',(await pg.locator('.v-dialog').last().innerText()).replace(/\s+/g,' ').slice(0,260)); await pg.keyboard.press('Escape'); await pg.waitForTimeout(500);
console.log('3 Simulate variant',await h.sim(),(await h.st('studies')).map(s=>s.name), cp(`grep volume: ${h.d}/*.yaml`));
}catch(x){console.log('ERR',x.message.slice(0,500));await h.shot('err')}
await h.stop();
h=await L.start(L.C+'/tpl/sbr','s2s');pg=h.pg; try{await h.unit('tank'); await pg.getByLabel('Label').first().fill('My tank'); await h.shot('sbr'); const l=pg.getByLabel(/temperature.?correction/i).first(); console.log('5 field shows',await l.count()&&await l.inputValue()); await pg.locator('.vue-flow__node[data-id="influent"]').click(); await h.idle(); await h.btn('Save').click(); await h.idle(); console.log('5',cp(`grep -n correction ${h.d}/flowsheet.yaml`),await h.st('errors'),await h.st('check_warnings'))}catch(x){console.log('ERR',x.message.slice(0,500))}
await h.stop()})()

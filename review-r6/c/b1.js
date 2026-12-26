const L=require('./lib.js');(async()=>{const h=await L.start(L.C+'/tpl/tank','b1');const {pg}=h;try{
console.log('SIM0',await h.sim());
await h.unit('tank'); await pg.getByLabel('Volume *').first().fill('300'); await h.btn('Apply changes').click(); await h.idle();
await h.tab('Studies'); await pg.waitForTimeout(2500); console.log('card', JSON.stringify((await h.st('studies')).map(s=>[s.name,s.state,s.reasons]))); await h.shot('card');
await pg.getByRole('button',{name:/Results/}).last().click(); await pg.waitForFunction(()=>window.trame.state.get('results_open')); await pg.waitForTimeout(500); console.log('note',JSON.stringify(await h.st('results_note'))); await h.shot('res'); await pg.keyboard.press('Escape'); await pg.waitForTimeout(400);
await pg.locator('[title^="Undo"]').click(); await h.idle();
await h.tab('Model'); await pg.waitForTimeout(3000); await h.shot('model');
const box=pg.locator('.ak-model input'); console.log(await box.count());
console.log(await pg.locator('.ak-model').innerText().then(t=>t.slice(0,1500)));
}catch(x){console.log('ERR',x.message);await h.shot('err')}await h.stop()})()

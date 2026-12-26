const L=require('./lib.js'),fs=require('fs');const cp=c=>require('child_process').execSync(c).toString();(async()=>{const h=await L.start(L.C+'/tpl/tank','b6');const {pg}=h;try{
// a study of flowsheet.yaml
await h.tab('Studies'); await h.btn('New study').click(); await pg.waitForFunction(()=>window.trame.state.get('study_dialog_open')); await pg.waitForTimeout(800);
const dlg=pg.locator('.v-dialog').last(); await dlg.getByLabel(/name/i).first().fill('steady'); 
await dlg.getByRole('button',{name:/Add a stream/}).click(); await pg.waitForTimeout(300); const inp=dlg.locator('input'); const n=await inp.count(); await inp.nth(n-2).fill('effluent'); await inp.nth(n-1).click(); await inp.nth(n-1).fill('TKN'); await dlg.getByRole('button',{name:/^Create/}).click(); await h.idle(); console.log(await h.st('study_error'));
// save as a variant in the same folder with another volume
await h.unit('tank'); await pg.getByLabel('Volume *').first().fill('300'); await h.btn('Apply changes').click(); await h.idle();
await pg.locator('input[placeholder="path/to/flowsheet.yaml"]').fill(h.d+'/variant.yaml'); await h.btn('Save').click(); await h.idle(); console.log(await h.msg());
await h.tab('Studies'); await pg.waitForTimeout(800); await pg.getByRole('button',{name:'Run',exact:true}).first().click(); await pg.waitForFunction(()=>window.trame.state.get('studies').some(s=>!s.running && s.has_results),null,{timeout:150000}); await h.idle();
console.log((await h.st('studies')).map(s=>[s.name,s.state,s.flowsheet,s.reasons,s.notes])); await h.shot('variant'); console.log((await h.st('nodes'))[1].data.summary);
await pg.getByRole('button',{name:/Results/}).last().click(); await pg.waitForFunction(()=>window.trame.state.get('results_open')); await pg.waitForTimeout(500);console.log((await h.st('results_measured')).rows, JSON.stringify(await h.st('results_note')),(await pg.locator('.v-dialog').last().innerText()).slice(0,500)); await pg.keyboard.press('Escape'); await pg.waitForTimeout(400);
console.log('Simulate on variant', await h.sim());
}catch(x){console.log('ERR',x.message);await h.shot('err')}await h.stop()})()

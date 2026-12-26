const L=require('./lib.js'),fs=require('fs');(async()=>{const h=await L.start(L.C+'/tpl/tank','b5');const {pg}=h;try{
// not-run study frozen with an unsaved edit, then run
await h.tab('Studies'); await h.btn('New study').click(); await pg.waitForFunction(()=>window.trame.state.get('study_dialog_open')); await pg.waitForTimeout(800);
const dlg=pg.locator('.v-dialog').last(); await dlg.getByLabel(/name/i).first().fill('s1');
await h.shot('dlg'); console.log((await dlg.innerText()).slice(0,1500));
// measured channels: typed, no Enter
const add=dlg.getByRole('button',{name:/Add a stream/}); console.log('adds',await add.count()); await add.first().click(); await pg.waitForTimeout(400); await h.shot('dlg2');

const inp=dlg.locator('input'); await inp.nth(8).fill('effluent'); await inp.nth(9).click(); await inp.nth(9).fill('SNH'); await pg.waitForTimeout(300);
// parameter row: value without name, and typed name not entered
await dlg.getByRole('button',{name:/Add a parameter/}).click(); await dlg.getByRole('button',{name:/Add a parameter/}).click(); await pg.waitForTimeout(400); await h.shot('dlg3');
const n=await inp.count(); for(let i=0;i<n;i++)console.log(i,await inp.nth(i).getAttribute('aria-labelledby'),await inp.nth(i).inputValue());
await inp.nth(3).fill('asm1.muH'); await inp.nth(4).fill('3'); await inp.nth(6).fill('2'); 
await dlg.getByRole('button',{name:/^Create/}).click(); await h.idle(); console.log('err',await h.st('study_error'),'open',await h.st('study_dialog_open'));
console.log(cp(`cat ${h.d}/studies/s1/study.yaml`));
await h.unit('tank'); await pg.getByLabel('Volume *').first().fill('300'); await h.btn('Apply changes').click(); await h.idle();
await h.tab('Studies'); await pg.waitForTimeout(800); await pg.getByRole('button',{name:'Freeze',exact:true}).first().click(); await h.idle(); await pg.waitForTimeout(1500);
await pg.getByRole('button',{name:'Run',exact:true}).first().click(); await pg.waitForFunction(()=>!window.trame.state.get('studies')[0].running && window.trame.state.get('studies')[0].has_results,null,{timeout:150000}); await h.idle();
console.log(await h.msg(), (await h.st('studies')).map(s=>[s.name,s.state,s.frozen]), cp(`grep volume: ${h.d}/studies/s1/snapshot/flowsheet.yaml ${h.d}/flowsheet.yaml`), (await h.st('nodes'))[1].data.summary);
}catch(x){console.log('ERR',x.message);await h.shot('err')}await h.stop()})();function cp(c){return require('child_process').execSync(c).toString()}

const L=require('./lib.js'),fs=require('fs');(async()=>{const h=await L.start(L.C+'/tpl/tank','b4');const {pg}=h;try{
console.log('SIM0',(await h.sim())[0].slice(0,110));
// (d) freeze with an applied, unsaved edit
await h.unit('tank'); await pg.getByLabel('Volume *').first().fill('300'); await h.btn('Apply changes').click(); await h.idle();
await h.tab('Studies'); await pg.waitForTimeout(800);
await pg.getByRole('button',{name:'Copy',exact:true}).first().click(); await h.idle(); await pg.waitForTimeout(1500);
await pg.getByRole('button',{name:'Freeze',exact:true}).first().click(); await h.idle(); await pg.waitForTimeout(1500);
console.log('freeze msg:',JSON.stringify(await h.msg()),(await h.st('studies')).map(s=>[s.name,s.state,s.frozen,s.reasons,s.notes]));
const f=cp('find '+h.d+'/studies -name "*.yaml" | xargs grep -H "volume:"'); console.log(f); console.log('canvas shows', (await h.st('nodes')).map(n=>n.data.summary));
// (a) pending edit then Undo
await h.unit('tank'); const v=pg.getByLabel('Volume *').first(); await v.fill('777'); await pg.locator('[title^="Undo"]').click(); await h.idle(); console.log('undo with pending 777 -> field',await v.inputValue(),'dirty',await h.st('sel_dirty'),(await h.st('nodes')).map(n=>n.data.summary));
await h.btn('Save').click(); await h.idle(); 
// (c) pending edit then file changed on disk
await v.fill('888'); await pg.waitForTimeout(300); fs.writeFileSync(h.d+'/flowsheet.yaml',h.file().replace(/volume: .*/,'volume: 1111.0')); await pg.waitForTimeout(4000); await h.idle(); console.log('disk change with typed 888: asked',await h.st('unsaved_open'),'msg',await h.msg(),'selected',await h.st('selected'),(await h.st('nodes')).map(n=>n.data.summary)); await h.shot('disk');
// (e) spec tab with pending
await h.unit('tank'); await pg.getByLabel('Volume *').first().fill('999'); await h.tab('Spec'); await pg.waitForTimeout(1500); console.log('Spec tab',(await h.st('spec_text')).match(/volume.*/)[0]);
}catch(x){console.log('ERR',x.message);await h.shot('err')}await h.stop()})()
function cp(c){return require('child_process').execSync(c).toString()}

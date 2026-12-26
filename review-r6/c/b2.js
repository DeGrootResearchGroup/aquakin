// Model-tab edits not applied, then Simulate / Open
const L=require('./lib.js');(async()=>{const h=await L.start(L.C+'/tpl/tank','b2');const {pg}=h;try{
console.log('SIM0',await h.sim());
await h.tab('Model'); await pg.waitForFunction(()=>window.trame.state.get('model_draft').parameters.length>0); await pg.waitForTimeout(1000);
// find muA value field
const i=await pg.evaluate(()=>window.trame.state.get('model_draft').parameters.findIndex(p=>p.name==='muA')); console.log('muA', await pg.evaluate(i=>window.trame.state.get('model_draft').parameters[i].value,i));
const vals=pg.locator('.ak-model').getByLabel('value',{exact:true}); console.log(await vals.count()); const v=vals.nth(i); console.log('field shows',await v.inputValue());
await v.fill('0.1'); await v.press('Tab'); await h.idle(); await h.shot('model_edited');
console.log('dirty',await h.st('model_dirty'),'valid',await h.st('model_valid'));
console.log('SIM after typing muA=0.1, not applied',await h.sim(), 'msg',await h.msg()); console.log('dirty still',await h.st('model_dirty'), 'files',require('fs').readdirSync(h.d));
await h.btn('Save').click(); await h.idle(); console.log('save msg', await h.msg());
// open the same file again: draft lost w/o question?
await h.btn('Open').click(); await pg.waitForTimeout(1500); await h.idle(); console.log('open: asked?',await h.st('unsaved_open'),'msg',await h.msg(),'dirty',await h.st('model_dirty'), 'muA', await pg.evaluate(()=>(window.trame.state.get('model_draft').parameters.find(p=>p.name==='muA')||{}).value));
}catch(x){console.log('ERR',x.message);await h.shot('err')}await h.stop()})()

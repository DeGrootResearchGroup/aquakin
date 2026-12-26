const L=require('./lib.js'),fs=require('fs');const cp=c=>{try{return require('child_process').execSync(c).toString()}catch(x){return 'none'}};
const msgs=[];
(async()=>{const h=await L.start(L.C+'/tpl/tank','s1');const {pg}=h;const body=async()=>(await pg.locator('body').innerText()).replace(/\s+/g,' ');
await pg.evaluate(()=>{window.__m=[];new MutationObserver(()=>{for(const e of document.querySelectorAll('.v-snackbar__content')){const t=e.innerText;if(t&&window.__m.at(-1)!==t)window.__m.push(t)}}).observe(document.body,{subtree:true,childList:true,characterData:true})});
try{
console.log('SIM base',await h.sim());
// 7: applied unsaved
await h.unit('tank'); await pg.getByLabel('Volume *').first().fill('300'); await h.btn('Apply changes').click(); await h.idle();
await h.tab('Studies'); await pg.waitForTimeout(3000); const b=await body(); console.log('7 page says', b.slice(b.indexOf('Studies'),b.indexOf('Studies')+900)); console.log('7 words unsaved/not saved/edited:', b.match(/unsaved|not saved|edited since|modified/gi), 'title',await pg.title());
await h.shot('s7'); await pg.getByRole('button',{name:'Results',exact:true}).last().click(); await pg.waitForFunction(()=>window.trame.state.get('results_open')); await pg.waitForTimeout(700); const dl=await pg.locator('.v-dialog').last().innerText(); console.log('7 results',dl.replace(/\s+/g,' ').slice(0,500)); await pg.keyboard.press('Escape'); await pg.waitForTimeout(500);
// 8 freeze
await pg.getByRole('button',{name:'Freeze',exact:true}).first().click(); await pg.waitForTimeout(2500); console.log('8 snapshot',cp(`grep -h volume: ${h.d}/studies/simulation/snapshot/*.yaml`),'file',cp(`grep volume: ${h.d}/flowsheet.yaml`),'card',(await h.st('studies')).map(s=>[s.name,s.state,s.frozen,s.reasons,s.notes]),'canvas',(await h.st('nodes'))[1].data.summary);
await pg.getByRole('button',{name:'Unfreeze',exact:true}).first().click(); await pg.waitForTimeout(600); await pg.getByRole('button',{name:'Unfreeze and delete'}).click(); await pg.waitForTimeout(1500);
// 2 model edits; also with the unit form's edit as control
await h.tab('Model'); await pg.waitForFunction(()=>window.trame.state.get('model_draft').parameters.length>0); await pg.waitForTimeout(1000);
const i=await pg.evaluate(()=>window.trame.state.get('model_draft').parameters.findIndex(p=>p.name==='muA')); const v=pg.locator('.ak-model').getByLabel('value',{exact:true}).nth(i); console.log('2 muA was',await v.inputValue()); await v.fill('0.05'); await v.press('Tab'); await h.idle();
console.log('2 apply button enabled',await h.st('model_dirty'), await h.st('model_valid'));
console.log('2 SIM',await h.sim(),'Model tab still dirty',await h.st('model_dirty'),'model files',cp(`ls ${h.d}/models`));
await pg.keyboard.press('Escape'); await h.tab('Checks'); await pg.waitForTimeout(400); const c=await body(); console.log('2 anywhere?',c.match(/model edits|edits of the model|not applied|unapplied/gi));
await h.btn('Save').click(); await h.idle(); 
console.log('toasts',await pg.evaluate(()=>window.__m));
// now apply, to get right number
await h.tab('Model'); await pg.waitForTimeout(500); await pg.locator('.ak-model').getByRole('button',{name:'Apply',exact:true}).first().click(); await pg.waitForTimeout(2500); await pg.locator('.v-dialog').last().getByRole('button',{name:/^Save/}).click(); await h.idle(); console.log('2 SIM applied',await h.sim());
}catch(x){console.log('ERR',x.message.slice(0,600));await h.shot('err')}await h.stop()})()

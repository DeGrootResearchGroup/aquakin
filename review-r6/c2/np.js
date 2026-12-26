const L=require('../c/lib.js'),fs=require('fs');(async()=>{const h=await L.start(L.C+'/tpl/tank','c2np');const {pg}=h;try{
const folder='/tmp/claude-0/s/454775769116/scratchpad/c2/work/newbsm1'; fs.rmSync(folder,{recursive:true,force:true});
await pg.getByRole('button',{name:'New project'}).click(); const dlg=pg.locator('.v-dialog').last(); await dlg.getByRole('button',{name:'Create'}).waitFor(); await pg.waitForTimeout(500); console.log((await dlg.innerText()).replace(/\n+/g,' | '));
await dlg.getByLabel(/^BSM1/).check(); await dlg.getByLabel('Project folder').fill(folder); await dlg.getByRole('button',{name:'Create'}).click(); await pg.waitForFunction(()=>window.trame.state.get('nodes').length===10); await h.idle();
console.log('checks',await h.st('errors'),await h.st('check_warnings'));
await h.tab('Studies'); await pg.waitForTimeout(1500); console.log(JSON.stringify((await h.st('studies')).map(s=>[s.name,s.state])));
const t=Date.now(); console.log('Simulate',await h.sim(),(Date.now()-t)/1000); const T=await h.st('results_streams'); console.log(JSON.stringify(T.columns),T.rows.map(r=>r.channel+' ['+r.unit+'] '+r.values.join(' / ')).join('\n'));
}catch(x){console.log('ERR',x.message);await h.shot('err')}await h.stop()})()

const L=require('./lib.js');(async()=>{const h=await L.start(L.C+'/tpl/sbr','b3');const {pg}=h;try{
await h.unit('tank'); 
const g=()=>pg.evaluate(()=>window.trame.state.get('sel_rows').filter(r=>/aeration/.test(r.key)).map(r=>r.key+'='+r.value));
console.log(await g()); await pg.getByLabel('Label').first().fill('My tank'); await h.shot('sbr'); await pg.locator('.vue-flow__node[data-id="influent"]').click(); await h.idle();
await h.btn('Save').click(); await h.idle(); console.log(await h.msg()); console.log(h.file().match(/    aeration:[\s\S]*?storage/)[0]); await h.tab('Checks'); console.log(await h.st('errors'), await h.st('check_warnings'));
}catch(x){console.log('ERR',x.message);await h.shot('err')}await h.stop()})()

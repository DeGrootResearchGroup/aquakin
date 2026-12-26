const L=require('./lib.js'),fs=require('fs');(async()=>{const h=await L.start('/tmp/claude-0/s/454775769116/scratchpad/i/work/w1','warn');const {pg}=h;try{
const s=h.d+'/studies/long/study.yaml'; fs.writeFileSync(s,fs.readFileSync(s,'utf8').replace('[ZZ]','[A]'));
const card=async()=>{await pg.waitForTimeout(1200); const t=(await pg.locator('.v-window-item--active').first().innerText()).replace(/\s+/g,' '); console.log('CARD',t.slice(0,900))};
await h.tab('Studies'); await card(); 
const run=async()=>{await pg.getByRole('button',{name:/^Run/}).first().click(); await pg.waitForTimeout(1200); if(await h.st('study_confirm_open')) await pg.getByRole('button',{name:/Replace results/}).click(); for(let i=0;i<60;i++){await pg.waitForTimeout(500); const x=(await h.st('studies'))[0]; if(x.state=='fresh'&&!x.running) break;} await card(); const x=(await h.st('studies'))[0]; console.log('state',x.state,JSON.stringify(x.warnings).slice(0,200));};
await run(); await pg.getByRole('button',{name:/^Results/}).first().click(); await pg.waitForTimeout(2500); console.log('RESULTS',(await pg.locator('.v-dialog').last().innerText()).replace(/\s+/g,' ').slice(0,700)); await h.shot('warn_res'); await pg.keyboard.press('Escape');
fs.writeFileSync(h.d+'/data/feed.csv',fs.readFileSync(h.d+'/data/feed.csv','utf8')+'20,50,10\n'); await pg.waitForTimeout(3000); await card(); await run();
await pg.getByRole('button',{name:/^Results/}).first().click(); await pg.waitForTimeout(2500); console.log('RESULTS2',(await pg.locator('.v-dialog').last().innerText()).replace(/\s+/g,' ').slice(0,500));
}catch(x){console.log('ERR',x.message);await h.shot('err')}await h.stop()})()

const L=require('./lib.js'),fs=require('fs');(async()=>{const h=await L.start(L.C+'/tpl/tank','i_readd');const {pg}=h;try{
const sp=['SI','SS','XI','XS','XB_H','XB_A','XP','SO','SNO','SNH','SND','XND','SALK'];
const matrix=async()=>{await pg.getByRole('button',{name:'Matrix',exact:true}).click(); await pg.waitForTimeout(900); return pg.locator('.v-dialog').last()};
const save=async(name)=>{await pg.waitForTimeout(2500); const d=pg.locator('.v-dialog').last(); console.log('DIALOG:',(await d.innerText()).replace(/\s+/g,' ').slice(0,500)); await d.getByRole('button',{name:/^Save/}).last().click(); await pg.waitForTimeout(2500); await h.idle(); console.log('MSG:',await h.msg());};
await h.tab('Model'); await pg.waitForTimeout(3000);
await pg.getByLabel('Remove XP',{exact:true}).click(); await h.idle();
let d=await matrix(); let c=(r,s,list)=>d.locator('tbody tr').nth(r).locator('input').nth(list.indexOf(s));
let l1=sp.filter(s=>s!='XP'); for(const r of [3,4]){await c(r,'XI',l1).fill('f_P'); await c(r,'XI',l1).blur();} await h.idle();
console.log('errors',JSON.stringify(await h.st('model_errors')),await h.st('model_valid')); await d.getByRole('button',{name:'Apply',exact:true}).click(); await save();
console.log(fs.readdirSync(h.d+'/models')); const f=h.d+'/models/'+fs.readdirSync(h.d+'/models')[0]; console.log(fs.readFileSync(f,'utf8'));
await pg.keyboard.press('Escape'); await pg.waitForTimeout(800);
// some days later: XP again, blank everywhere
await pg.getByLabel('name of a species to add').fill('XP'); await pg.getByRole('button',{name:/^Add$/}).first().click(); await h.idle(); 
d=await matrix(); const l2=[...l1,'XP']; for(const r of [3,4]) console.log('cell shown for XP, decay row',r,JSON.stringify(await c(r,'XP',l2).inputValue())); await h.shot('readd_before');
await d.getByRole('button',{name:'Apply',exact:true}).click(); await save(); await h.shot('readd_after');
const st=await h.st('model_draft'); for(const r of [3,4]) console.log(st.reactions[r].name, st.reactions[r].stoichiometry.filter(e=>e.value).map(e=>e.species+': '+e.value).join(', ')); console.log(fs.readFileSync(f,'utf8'));
}catch(x){console.log('ERR',x.message);await h.shot('err')}await h.stop()})()

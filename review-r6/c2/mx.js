const L=require('../c/lib.js'),fs=require('fs');(async()=>{const h=await L.start(L.C+'/tpl/tank','c2mx');const {pg}=h;try{
// influent table in the page: edit, clear, filter, constant
await h.unit('feed'); const tb=pg.locator('.ak-species-table'); await tb.getByLabel('SNH',{exact:true}).fill('30 + 5*sin(2*pi*t)'); await tb.getByLabel('XS',{exact:true}).fill(''); await tb.getByPlaceholder('Filter species').fill('SAL'); await pg.waitForTimeout(200); await tb.getByLabel('SALK',{exact:true}).fill('6'); await h.btn('Apply changes').click(); await h.idle(); console.log('dirty',await h.st('sel_dirty')); await h.btn('Save').click(); await h.idle(); console.log(h.file().match(/composition:[\s\S]*?constants/)[0]);
// undo while typing, then save
await h.tab('Model'); await pg.waitForTimeout(3000); const txt=await pg.locator('.ak-model').innerText(); console.log(txt.slice(0,900)); await h.shot('../c2/model');
console.log((await pg.locator('.ak-model button').allInnerTexts()).join(' | '));
const mb=pg.getByRole('button',{name:/matrix/i}).first(); await mb.click(); await pg.waitForTimeout(800); const dlg=pg.locator('.v-dialog').last(); console.log((await dlg.innerText()).slice(0,700)); await h.shot('../c2/matrix');
const boxes=dlg.locator('tbody input'); console.log('boxes',await boxes.count()); const st=await h.st('model_draft'); const row=st.reactions[0]; console.log(row.stoichiometry.map(s=>s.species+'='+s.value).join(' '));
await fs.promises.writeFile('/tmp/claude-0/s/454775769116/scratchpad/c2/dlg.html',await dlg.innerHTML());
}catch(x){console.log('ERR',x.message);await h.shot('../c2/err')}await h.stop()})()

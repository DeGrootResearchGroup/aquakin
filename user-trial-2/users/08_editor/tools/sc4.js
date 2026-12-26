const d=page.getByRole('dialog').last();
const add=async(h,l)=>{for(const v of l){await h.click({force:true});await h.fill(v);await W(300);await h.press('Enter');await W(400)}await h.press('Tab');await W(300)};
for(const [i,ch,l] of [[0,'SNH','3'],[1,'TN','15']]){const h=d.getByRole('combobox',{name:'Channel',exact:true}).nth(i);await h.click({force:true});await h.fill(ch);await W(500);await page.getByRole('option',{name:ch,exact:true}).click();await W(300);await d.getByLabel('Limit',{exact:true}).nth(i).fill(l)}
const all=d.getByRole('combobox');const n=await all.count();const names=await all.evaluateAll(e=>e.map(x=>(x.closest('.v-input')||x).innerText.slice(0,40)));console.log(n,names.join(' ; '));
await d.getByRole('button',{name:'Add a stream'}).click();await W(800);
const s=d.getByRole('combobox',{name:'Stream',exact:true}).first();await s.click({force:true});await W(600);await page.getByRole('option',{name:'activated_sludge_tank1_aerobic.out'}).click();await W(500);
await add(d.getByRole('combobox',{name:/Channels \(all/}).first(),['TSS']);
await page.screenshot({path:'shots/43.png'});
// effluent channels: the unlabelled chooser just above Limits
await d.getByText('Effluent channels',{exact:true}).scrollIntoViewIfNeeded();
const lb=await d.getByText('Effluent channels',{exact:true}).boundingBox();
console.log(lb);
await page.mouse.click(lb.x+300,lb.y+85);await W(500);
for(const v of ['SNH','NOx','TN','TSS','COD','T']){await page.keyboard.type(v);await W(300);await page.keyboard.press('Enter');await W(400)}
await page.keyboard.press('Tab');await W(500);

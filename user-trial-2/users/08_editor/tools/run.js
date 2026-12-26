const d=page.getByRole('dialog').last();
await d.getByRole('button',{name:'Create'}).click();await W(3000);await page.screenshot({path:'shots/45_created.png'});
let t=await page.locator('body').innerText();console.log(t.slice(t.indexOf('STUDIES OF'),t.indexOf('Drag a unit')));
const card=page.locator('.v-card, .q-card').filter({hasText:'waste_and_winter'}).last();
console.log(await card.count());
await card.getByText('Run',{exact:true}).click();
for(let i=0;i<28;i++){await W(3000);t=await page.locator('body').innerText();const s=t.slice(t.indexOf('STUDIES OF'),t.indexOf('Drag a unit'));if(i==2)console.log('---',s);if(/waste_and_winter[\s\S]{0,40}(fresh|failed)/.test(s))break}
console.log('---',t.slice(t.indexOf('STUDIES OF'),t.indexOf('Drag a unit')),t.slice(t.indexOf('Expression controller')));

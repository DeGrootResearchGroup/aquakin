const d=page.getByRole('dialog').last();
await d.getByRole('button',{name:'Add a scenario'}).click();await W(1000);
await page.screenshot({path:'shots/39_scn.png'});
console.log((await d.getByRole('button').allInnerTexts()).join('|'));
await d.getByRole('button',{name:'Add a parameter'}).last().click();await W(900);
const labs=await d.locator('.v-label, label').allInnerTexts();console.log(labs.slice(0,30).join('|'));
const cb=d.getByRole('combobox',{name:/arameter/});console.log(await cb.count());
await cb.last().click({force:true});await W(1000);const o=await page.getByRole('option').allInnerTexts();console.log(o.length,o.filter(x=>!x.startsWith('asm1.')).join('\n'));

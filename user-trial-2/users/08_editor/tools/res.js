const card=page.locator('.v-card, .q-card').filter({hasText:'waste_and_winter'}).last();
await card.getByText('Results',{exact:true}).click();await W(2500);
const t=await page.locator('body').innerText();console.log(t.slice(t.indexOf('Results of waste')));

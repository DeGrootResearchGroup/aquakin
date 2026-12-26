await page.getByPlaceholder('path/to/flowsheet.yaml').fill('my_plant.yaml');await page.getByRole('button',{name:'Open'}).click();await W(3500);
await page.getByRole('tab',{name:'Studies'}).click();await W(2500);await page.screenshot({path:'shots/52_reopened.png'});
let t=await page.locator('body').innerText();console.log(t.slice(t.indexOf('STUDIES OF'),t.indexOf('Drag a unit')));
await page.locator('.v-card').filter({hasText:'waste_and_winter'}).last().getByText('Results',{exact:true}).click();await W(2500);t=await page.locator('body').innerText();console.log(t.slice(t.indexOf('Results of waste'),t.indexOf('Results of waste')+200),t.match(/effluent.SNH\t.*/g));
await page.getByRole('button',{name:'Close'}).click();await W(500);
await page.mouse.click(28,32);await W(1200);await page.screenshot({path:'shots/53_menu.png'});await page.mouse.click(28,32);await W(500);
await page.getByRole('tab',{name:'Spec'}).click();await W(1200);

await page.getByRole('button',{name:'Replace results'}).click();
for(let i=0;i<20;i++){await W(3000);const t=await page.locator('body').innerText();if(/\nfresh\n/.test(t))break}
await W(1000);await page.screenshot({path:'shots/35.png'});
if(!(await page.getByText('Results of simulation_my_plant').isVisible()))await page.getByText('Results',{exact:true}).last().click();
await W(1500);const t=await page.locator('body').innerText();console.log(t.slice(t.indexOf('Results of simulation')));await page.screenshot({path:'shots/36_base_results.png'});
await page.getByRole('button',{name:'Close'}).click();await W(700);
await page.getByRole('button',{name:'New study'}).click();await W(1500);
const d=page.getByRole('dialog').last();await d.getByRole('combobox',{name:'Kind'}).click({force:true});await W(800);console.log(await page.getByRole('option').allInnerTexts());

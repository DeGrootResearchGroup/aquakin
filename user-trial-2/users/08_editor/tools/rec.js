const box=page.getByPlaceholder('path/to/flowsheet.yaml');
await box.fill('check_small_clarifier_winter.yaml');await page.getByRole('button',{name:'Save',exact:true}).click();await W(2500);console.log(await box.inputValue());await page.screenshot({path:'shots/60_saveas.png'});
await page.getByRole('button',{name:'Simulate'}).click();let t;
for(let i=0;i<22;i++){await W(3000);t=await page.locator('body').innerText();if(/Results of simulation_check/.test(t))break}
await page.getByText('Flow and species').click();await W(800);t=await page.locator('body').innerText();console.log(t.slice(t.indexOf('Results of simulation_check')).slice(0,1200));
await page.screenshot({path:'shots/61_small.png'});
await page.getByRole('button',{name:'Close'}).click();await W(500);
await box.fill('my_plant.yaml');await page.getByRole('button',{name:'Open'}).click();await W(3500);console.log(await box.inputValue());
await page.getByText('Final clarifier',{exact:true}).first().click();await W(1500);await page.getByRole('tab',{name:'Unit'}).click();await W(700);
const a=page.getByLabel('Area *',{exact:true});console.log('area',await a.inputValue());await a.fill('500');await a.blur();await page.getByText('Apply changes').click();await W(1500);
await page.getByText('Influent',{exact:true}).nth(0).click();await W(1500);const q=page.getByLabel('T',{exact:true});console.log('T',await q.inputValue());await q.fill('287.15');await q.blur();await page.getByText('Apply changes').click();await W(1500);
await page.getByRole('button',{name:'Save',exact:true}).click();await W(2500);
await page.getByRole('tab',{name:'Studies'}).click();await W(2500);t=await page.locator('body').innerText();console.log(t.slice(t.indexOf('STUDIES OF'),t.indexOf('Drag a unit')));

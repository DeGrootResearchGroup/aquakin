const g=page.getByText('limit_1 (g_N/m³)').first();await g.scrollIntoViewIfNeeded();await W(500);await page.mouse.move(800,600);await page.mouse.wheel(0,250);await W(600);
await page.screenshot({path:'shots/57_chart.png'});
const svg=page.getByRole('dialog').last().locator('svg').filter({hasText:'limit_1'}).last();console.log(await svg.count());
if(await svg.count())await svg.screenshot({path:'manager_ammonia_vs_waste.png'});
await svg.click({button:'right'}).catch(()=>0);
console.log((await page.getByRole('dialog').last().getByRole('button').allInnerTexts()).join('|'));
await page.getByRole('button',{name:'Close'}).click();await W(600);
// separate file: smaller clarifier, winter
await page.getByText('Final clarifier',{exact:true}).first().click();await W(1500);
await page.getByRole('tab',{name:'Unit'}).click();await W(700);
const a=page.getByLabel('Area *',{exact:true});await a.fill('350');await a.blur();await page.getByText('Apply changes').click();await W(1500);
await page.getByText('Influent',{exact:true}).nth(0).click();await W(1500);const q=page.getByLabel('T',{exact:true});await q.fill('282.15');await q.blur();await page.getByText('Apply changes').click();await W(1500);
await page.getByPlaceholder('path/to/flowsheet.yaml').fill('check_small_clarifier_winter.yaml');
await page.getByRole('button',{name:'Simulate'}).click();let t;
for(let i=0;i<22;i++){await W(3000);t=await page.locator('body').innerText();if(/Results of simulation_check/.test(t))break}
await page.getByText('Flow and species').click();await W(800);t=await page.locator('body').innerText();console.log(t.slice(t.indexOf('Results of simulation_check')).slice(0,1200));

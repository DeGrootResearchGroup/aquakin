await wire(504,434,526,414);await wire(797,454,995,457);await wire(1184,497,975,677);await wire(1194,697,526,434);
await W(3000);await page.getByRole('tab',{name:/Checks/}).click();await W(1000);await page.screenshot({path:'shots/22_wired.png'});
await page.getByRole('tab',{name:'Unit'}).click();await W(800);
await page.mouse.move(1430,800);
for(const [u,l,n] of [['Influent','T',0],['Aeration basin','DO setpoint',1],['Aeration basin','Condition T',0],['Aeration basin','Input port names',0],['Final clarifier','Area *',0]]){
await page.getByText(u,{exact:true}).first().click();await W(1800);await page.getByLabel(l,{exact:true}).nth(n).focus();await W(900);const t=await page.locator('body').innerText();const i=t.indexOf('Drag a unit onto');console.log('##',u,l,'\n',t.slice(i-450,i))}

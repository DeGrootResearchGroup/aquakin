const f=async(l,v,n=0)=>{const e=page.getByLabel(l,{exact:true}).nth(n);await e.fill(String(v));await e.blur();await W(250)};
await page.getByRole('tab',{name:'Unit'}).click();await W(500);
await f('T',287.15);await page.getByText('Apply changes').click();await W(2500);
await page.screenshot({path:'shots/11_infok.png'});
await page.getByText('activated_sludge_tank1',{exact:true}).first().click();await W(2000);
await f('Label','Aeration basin');
console.log(await page.getByLabel('Name *').count());

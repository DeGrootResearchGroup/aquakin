const f=async(l,v,n=0)=>{const e=page.getByLabel(l,{exact:true}).nth(n);await e.fill(String(v));await e.blur();await W(250)};
for(let i=0;i<3;i++){await page.getByText('Add a value').nth(1).click();await W(500)}
const names=['COD','TKN','ammonia','alkalinity'],vals=[400,38,26,250];
for(let i=0;i<4;i++){await f('name',names[i],i);await f('value',vals[i],i)}
await f('Q',5000);await f('T',14);await f('Label','Influent');
await page.getByText('Apply changes').click();await W(3500);

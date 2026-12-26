const f=async(l,v,n=0)=>{const e=page.getByLabel(l,{exact:true}).nth(n);await e.fill(String(v));await e.blur();await W(250)};
for(let i=0;i<2;i++){await page.getByText('Add a zone').click();await W(600)}
const L=await page.locator('input').evaluateAll(e=>e.map(x=>x.getAttribute('aria-label')));console.log(L.join('|'));
await f('Name *','anoxic',0);await f('Volume *',600,0);await f('Name *','aerobic',1);await f('Volume *',1800,1);
await page.getByText('aerated',{exact:true}).nth(1).click();
await f('DO setpoint',2,1);
await f('Internal recycle',15000);await f('Input port names','feed, ras');
await page.screenshot({path:'shots/13_tank_filled.png'});
await page.getByText('Apply changes').click();await W(3500);

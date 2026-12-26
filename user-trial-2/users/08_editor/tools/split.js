const f=async(l,v,n=0)=>{const e=page.getByLabel(l,{exact:true}).nth(n);await e.fill(String(v));await e.blur();await W(250)};
await f('Label','Final clarifier');await f('Area *',500);await f('Height *',4);await f('Underflow Q',5110);
await page.getByText('Apply changes').click();await W(2500);await page.screenshot({path:'shots/16_clar.png'});
await page.getByLabel('Name of the overflow stream').click();await W(700);await page.screenshot({path:'shots/17_streamname.png'});await page.keyboard.press('Escape');
await drag('Setpoint splitter',980,700);await W(2500);

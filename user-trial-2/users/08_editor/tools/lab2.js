const f=async(l,v,n=0)=>{const e=page.getByLabel(l,{exact:true}).nth(n);await e.fill(String(v));await e.blur();await W(250)};
await f('name','total_cod',0);await f('name','tkn',1);
await page.getByText('Apply changes').click();await W(3500);
console.log(await page.locator('.text-negative, [class*=negative]').allInnerTexts());
await page.screenshot({path:'shots/09_T14.png'});
await page.getByRole('tab',{name:/Checks/}).click();await W(1000);await page.screenshot({path:'shots/10_checks.png'});

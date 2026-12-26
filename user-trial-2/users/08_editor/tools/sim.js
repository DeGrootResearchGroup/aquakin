await page.getByRole('button',{name:'Simulate'}).click();await W(4000);await page.screenshot({path:'shots/26_running.png'});
for(let i=0;i<18;i++){await W(4000);const t=await page.locator('body').innerText();if(/SNH|effluent/i.test(t)&&!/running/i.test(t))break}
await W(1500);const t=await page.locator('body').innerText();console.log(t.slice(0,3500));

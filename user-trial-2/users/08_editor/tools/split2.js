await page.getByRole('combobox',{name:'Name of the overflow stream'}).click({force:true});await W(900);await page.screenshot({path:'shots/17_streamname.png'});await page.keyboard.press('Escape');await W(300);
await drag('Setpoint splitter',980,700);await W(2500);await page.mouse.move(1430,800);

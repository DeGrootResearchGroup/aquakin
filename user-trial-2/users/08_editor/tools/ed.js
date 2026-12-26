const d=page.getByRole('dialog').last();
await page.getByRole('option',{name:'activated_sludge_tank1_aerobic.out'}).click();await W(900);
const h=d.getByRole('combobox',{name:/Channels/});
const add=async(i,l)=>{for(const v of l){await h.nth(i).click({force:true});await h.nth(i).fill(v);await W(300);await h.nth(i).press('Enter');await W(400)}await h.nth(i).press('Escape');await W(300)};
await add(2,['TSS','SNH','SNO','SO']);await add(0,['SNH','SALK']);
await page.screenshot({path:'shots/32_edit.png'});
if(await d.isVisible()){await d.getByRole('button',{name:'Save',exact:true}).click();await W(2500);}
await page.screenshot({path:'shots/33_aftersave.png'});
await page.getByText('Run',{exact:true}).last().click();await W(2500);await page.screenshot({path:'shots/34_ask.png'});const t=await page.locator('body').innerText();console.log(t.slice(-700));

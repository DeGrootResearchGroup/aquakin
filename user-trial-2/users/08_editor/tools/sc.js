await page.getByRole('option',{name:'Scenarios'}).click();await W(1500);
const d=page.getByRole('dialog').last();await d.getByLabel('Name',{exact:true}).fill('waste_and_winter');
const t=await page.locator('body').innerText();console.log(t.slice(t.indexOf('New study\nName')));
const bs=await d.getByRole('button').allInnerTexts();console.log(bs.join('|'));

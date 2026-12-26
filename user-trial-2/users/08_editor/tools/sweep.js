await page.getByRole('tab',{name:'Studies'}).click();await W(800);
await page.getByRole('button',{name:'New study'}).click();await W(1500);
const d=page.getByRole('dialog').last();await d.getByRole('combobox',{name:'Kind'}).click({force:true});await W(700);await page.getByRole('option',{name:'Scenarios'}).click();await W(1000);
await d.getByLabel('Name',{exact:true}).fill('chart_waste_by_temperature');
await d.getByRole('button',{name:'Add a swept parameter'}).click();await W(700);await d.getByRole('button',{name:'Add a swept parameter'}).click();await W(700);
await d.getByText('Sweep',{exact:true}).scrollIntoViewIfNeeded();
console.log((await d.locator('label').allInnerTexts()).join('|'));

const d=page.getByRole('dialog').last();
await page.keyboard.press('Escape');await W(300);
if(!(await d.isVisible())){console.log('dialog gone')}
await d.locator('button:has(.mdi-close), button[aria-label*=emove]').first().click();await W(700);
const S=[['waste_80',{'clarifier1.underflow_Q':5080}],['waste_110',{'clarifier1.underflow_Q':5110}],['waste_160',{'clarifier1.underflow_Q':5160}],['winter_9C',{'activated_sludge_tank1_anoxic.T':282.15,'activated_sludge_tank1_aerobic.T':282.15}]];
let nv=0;
for(let i=0;i<S.length;i++){ if(i)await d.getByRole('button',{name:'Add a scenario'}).click();await W(500);
 await d.getByLabel('Scenario',{exact:true}).nth(i).fill(S[i][0]);
 for(const [p,v] of Object.entries(S[i][1])){await d.getByRole('button',{name:'Add a value'}).nth(i).click();await W(500);
  const cb=d.getByRole('combobox',{name:/^Parameter/}).nth(nv);await cb.click({force:true});await cb.fill(p);await W(500);await page.getByRole('option',{name:p,exact:true}).click();await W(400);
  await d.getByLabel('Value',{exact:true}).nth(nv).fill(String(v));nv++}
}
await page.screenshot({path:'shots/41_scen.png'});
await d.getByRole('button',{name:'Add a limit'}).click();await W(700);await d.getByRole('button',{name:'Add a limit'}).click();await W(700);
await d.getByRole('button',{name:'Add a stream'}).scrollIntoViewIfNeeded();
console.log((await d.locator('label').allInnerTexts()).join('|'));
await d.getByRole('button',{name:'Add a limit'}).scrollIntoViewIfNeeded();

await page.getByRole('button',{name:'Close'}).click();await W(700);
const card=page.locator('.v-card, .q-card').filter({hasText:'waste_and_winter'}).last();
await card.getByText('Edit',{exact:true}).click();await W(2500);
const d=page.getByRole('dialog').last();
const setp=async(k,p,v)=>{const cb=d.getByRole('combobox',{name:/^Parameter/}).nth(k);await cb.click({force:true});await cb.fill(p);await W(600);await page.getByRole('option',{name:p,exact:true}).click();await W(400);await d.getByLabel('Value',{exact:true}).nth(k).fill(String(v))};
console.log(await d.getByLabel('Scenario',{exact:true}).evaluateAll(e=>e.map(x=>x.value)), await d.getByLabel('Value',{exact:true}).evaluateAll(e=>e.map(x=>x.value)));
await d.getByLabel('Scenario',{exact:true}).nth(3).fill('winter_9C_waste_80');
await setp(3,'influent1.T_offset',-5);await setp(4,'clarifier1.underflow_Q',5080);
let k=5;for(const [n,q] of [['winter_9C_waste_110',5110],['winter_9C_waste_160',5160]]){await d.getByRole('button',{name:'Add a scenario'}).click();await W(500);const i=k==5?4:5;
await d.getByLabel('Scenario',{exact:true}).nth(i).fill(n);
for(const [p,v] of [['influent1.T_offset',-5],['clarifier1.underflow_Q',q]]){await d.getByRole('button',{name:'Add a value'}).nth(i).click();await W(500);await setp(k,p,v);k++}}
await d.getByLabel('Scenario',{exact:true}).nth(4).scrollIntoViewIfNeeded();await page.screenshot({path:'shots/48_winter.png'});
await d.getByRole('button',{name:'Save',exact:true}).click();await W(2500);
await card.getByText('Run',{exact:true}).click();await W(1500);await page.getByRole('button',{name:'Replace results'}).click();await W(4000);let t;
for(let i=0;i<20;i++){await W(3000);t=await page.locator('body').innerText();if(/waste_and_winter[\s\S]{0,40}(fresh|failed)/.test(t))break}
await card.getByText('Results',{exact:true}).click();await W(2500);
t=await page.locator('body').innerText();console.log(t.slice(t.indexOf('Results of waste')));

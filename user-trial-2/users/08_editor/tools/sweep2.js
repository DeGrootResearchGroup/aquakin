const d=page.getByRole('dialog').last();
for(const [k,p,v] of [[0,'clarifier1.underflow_Q','5080, 5095, 5110, 5125, 5140, 5160'],[1,'influent1.T_offset','0, -5']]){const cb=d.getByRole('combobox',{name:/^Parameter/}).nth(k);await cb.click({force:true});await cb.fill(p);await W(600);await page.getByRole('option',{name:p,exact:true}).click();await W(400);await d.getByLabel('Values, separated by commas',{exact:true}).nth(k).fill(v)}
await d.getByRole('button',{name:'Add a limit'}).click();await W(500);await d.getByRole('button',{name:'Add a limit'}).click();await W(500);
for(const [i,ch,l] of [[0,'SNH','3'],[1,'TN','15']]){const h=d.getByRole('combobox',{name:'Channel',exact:true}).nth(i);await h.click({force:true});await h.fill(ch);await W(500);await page.getByRole('option',{name:ch,exact:true}).click();await W(300);await d.getByLabel('Limit',{exact:true}).nth(i).fill(l)}
await d.getByRole('button',{name:'Create'}).click();await W(2500);
const card=page.locator('.v-card').filter({hasText:'chart_waste'}).last();
await card.getByText('Run',{exact:true}).click();await W(3000);let t;
for(let i=0;i<20;i++){await W(3000);t=await page.locator('body').innerText();if(/chart_waste_by_temperature[\s\S]{0,40}(fresh|failed)/.test(t))break}
await card.getByText('Results',{exact:true}).click();await W(4000);
t=await page.locator('body').innerText();console.log(t.slice(t.indexOf('Results of chart')).slice(0,5500));

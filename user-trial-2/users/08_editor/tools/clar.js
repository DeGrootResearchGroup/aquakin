const mv=async(t,x,y)=>{const b=await page.getByText(t,{exact:true}).first().boundingBox();await page.mouse.move(b.x+15,b.y+6);await page.mouse.down();await page.mouse.move(x,y,{steps:10});await page.mouse.up();await W(800)};
await page.locator('.react-flow, body').first().waitFor();
const inf=page.locator('text=influent1 · Influent');
{const b=await inf.boundingBox();await page.mouse.move(b.x+15,b.y+6);await page.mouse.down();await page.mouse.move(330,300,{steps:10});await page.mouse.up();await W(800)}
{const b=await page.locator('text=activated_sludge_tank1 · Activated').boundingBox();await page.mouse.move(b.x+15,b.y+6);await page.mouse.down();await page.mouse.move(560,300,{steps:10});await page.mouse.up();await W(800)}
await drag('Secondary clarifier',980,300);await W(1500);
await T('body',100);

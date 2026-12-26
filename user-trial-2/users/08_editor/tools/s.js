// usage: node s.js "<js body>" shotname
const {chromium}=require('playwright');const fs=require('fs');
(async()=>{const b=await chromium.connectOverCDP('http://localhost:9333');
const c=b.contexts()[0]||await b.newContext();
let page=c.pages()[0]||await c.newPage();
await page.setViewportSize({width:1600,height:1000});
page.setDefaultTimeout(8000);
const URL_=(fs.readFileSync('server.log','utf8').match(/http:\S+/g)||[]).pop();
const T=async(s,n=2500)=>{const t=await page.locator(s||'body').first().innerText();console.log(t.slice(0,n))};
const W=ms=>page.waitForTimeout(ms);
const drag=async(n,x,y)=>{await page.evaluate(([n,x,y])=>{let e=[...document.querySelectorAll('[draggable=true]')].find(q=>q.innerText.trim().endsWith(n));const d=new DataTransfer();const o={bubbles:true,cancelable:true,dataTransfer:d,clientX:x,clientY:y};e.dispatchEvent(new DragEvent('dragstart',o));const t=document.elementFromPoint(x,y);t.dispatchEvent(new DragEvent('dragenter',o));t.dispatchEvent(new DragEvent('dragover',o));t.dispatchEvent(new DragEvent('drop',o));e.dispatchEvent(new DragEvent('dragend',o))},[n,x,y]);await W(1500)};
const wire=async(x1,y1,x2,y2)=>{await page.mouse.move(x1,y1);await page.mouse.down();await page.mouse.move((x1+x2)/2,(y1+y2)/2,{steps:6});await page.mouse.move(x2,y2,{steps:6});await page.mouse.up();await W(700)};
const body=fs.existsSync(process.argv[2])?fs.readFileSync(process.argv[2],'utf8'):process.argv[2];
try{await (new (Object.getPrototypeOf(async()=>{}).constructor)('page','T','W','URL_','c','drag','wire',body))(page,T,W,URL_,c,drag,wire)}catch(e){console.log('ERR',String(e.message).slice(0,900))}
if(process.argv[3])await page.screenshot({path:'shots/'+process.argv[3]+'.png'});
process.exit(0)})()

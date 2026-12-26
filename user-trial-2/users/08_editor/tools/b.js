const {chromium}=require('playwright');
(async()=>{const b=await chromium.launch({args:['--remote-debugging-port=9333','--window-size=1600,1000']});await new Promise(()=>{})})()

const puppeteer=require('puppeteer-core');
const path=require('path');
(async()=>{const b=await puppeteer.launch({executablePath:process.env.CHROME||'/usr/bin/google-chrome',args:['--no-sandbox','--allow-file-access-from-files']});
const p=await b.newPage();
const url='file://'+path.resolve(__dirname,'poster.html');
await p.goto(url,{waitUntil:'networkidle0'});await p.evaluateHandle('document.fonts.ready');
// overflow check: does content exceed the page?
const r=await p.evaluate(()=>{const pg=document.querySelector('.page');const f=[...document.querySelectorAll('.page > *')].pop().getBoundingClientRect();const kids=[...document.querySelectorAll('.page > *')].map(e=>Math.round(e.getBoundingClientRect().height/3.7795));console.log('kids',JSON.stringify(kids));
  const rows=[...document.querySelectorAll('.page > *')].map(e=>Math.round(e.getBoundingClientRect().height/3.7795));
  return {pageH:pg.getBoundingClientRect().height/3.7795,footerBottom:f.bottom/3.7795,scrollH:pg.scrollHeight/3.7795,rows};});
console.log(JSON.stringify(r));
await p.pdf({path:'foresight_poster_A0.pdf',width:'841mm',height:'1189mm',printBackground:true,preferCSSPageSize:true});
await p.setViewport({width:Math.round(841*3.7795),height:Math.round(1189*3.7795),deviceScaleFactor:0.25});
await p.screenshot({path:'preview.png'});
await b.close();})();

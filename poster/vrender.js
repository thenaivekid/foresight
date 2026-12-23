// render variants/<name>.html -> variants/<name>.png (+ column heights in mm)
const puppeteer=require('puppeteer-core');const path=require('path');
(async()=>{const b=await puppeteer.launch({executablePath:process.env.CHROME||'/usr/bin/google-chrome',args:['--no-sandbox']});
for(const n of process.argv.slice(2)){
 const p=await b.newPage();await p.goto('file://'+path.resolve(__dirname,'variants',n+'.html'),{waitUntil:'networkidle0'});
 await p.evaluateHandle('document.fonts.ready');
 const r=await p.evaluate(()=>{const mm=x=>Math.round(x/3.7795);const pg=document.querySelector('.page');
   const cols=[...document.querySelectorAll('.colL,.colR')].map(c=>{const kids=[...c.children];const last=kids[kids.length-1].getBoundingClientRect();return {top:mm(c.getBoundingClientRect().top),contentBottom:mm(last.bottom)}});
   return {scroll:mm(pg.scrollHeight),cols};});
 console.log(n,JSON.stringify(r));
 await p.setViewport({width:Math.round(841*3.7795),height:Math.round(1189*3.7795),deviceScaleFactor:0.25});
 await p.screenshot({path:path.resolve(__dirname,'variants',n+'.png')});
 if(process.env.PDF) await p.pdf({path:path.resolve(__dirname,'variants',n+'.pdf'),width:'841mm',height:'1189mm',printBackground:true});
 await p.close();}
await b.close();})();

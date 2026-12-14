// Real App/Studio/Three.js integration using recorded real local inference images.
// Network fixtures exercise routing, errors and navigation without repeating GPU work.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const puppeteer = require('../frontend/node_modules/puppeteer-core');

async function main() {
  const root = path.resolve(__dirname, '..');
  const output = path.join(root, 'outputs/v3-project-integration');
  fs.mkdirSync(output, {recursive:true});
  const captureWall={id:'local_v3_test',is_exterior:true,geometry_fixed:true,height_m:2.5,
    polygon_meters:[[0,0],[8.5,0],[8.5,.2],[0,.2]],openings:[
      {type:'door',position_along_wall_m:4.25,width_m:1.05,height_m:1.9,sill_m:0},
      {type:'window',position_along_wall_m:1.8,width_m:1.3,height_m:1.05,sill_m:.9},
      {type:'window',position_along_wall_m:6.7,width_m:1.3,height_m:1.05,sill_m:.9}]};
  for(const model of ['pix2pix','v3']){
    const file=path.join(output,`api-${model}.json`);
    if(!fs.existsSync(file)||process.argv.includes('--capture')){
      console.log(`Capturing real ${model} inference from the local API…`);
      const response=await fetch('http://127.0.0.1:8000/facade/generate',{
        method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({wall:captureWall,style:null,model}),signal:AbortSignal.timeout(390000)});
      assert.ok(response.ok,await response.clone().text());
      fs.writeFileSync(file,JSON.stringify(await response.json()));
    }
  }
  const recorded = Object.fromEntries(['pix2pix','v3'].map(model => [model,
    JSON.parse(fs.readFileSync(path.join(output, `api-${model}.json`), 'utf8'))]));
  fs.writeFileSync(path.join(output,'layout.png'),Buffer.from(recorded.v3.sketch_base64.split(',')[1],'base64'));
  const front = captureWall;
  const walls = [front,
    {id:'east',polygon_meters:[[8.3,0],[8.5,0],[8.5,6],[8.3,6]],is_exterior:true,height_m:2.5,openings:[]},
    {id:'south',polygon_meters:[[0,5.8],[8.5,5.8],[8.5,6],[0,6]],is_exterior:true,height_m:2.5,openings:[]},
    {id:'west',polygon_meters:[[0,0],[.2,0],[.2,6],[0,6]],is_exterior:true,height_m:2.5,openings:[]}];
  const openings=front.openings.map((opening,index)=>({...opening,id:'opening_'+index,
    associated_wall:front.id,position_meters:[8.5-opening.position_along_wall_m,.1]}));
  const analysis = {total_area_m2:45,num_rooms:1,walls,
    doors:openings.filter(o=>o.type==='door'),windows:openings.filter(o=>o.type==='window'),
    rooms:[{room_type:'Living Room',surface_m2:45,confidence:.8,polygon_points:[[.2,.2],[8.3,.2],[8.3,5.8],[.2,5.8]]}],
    envelope:[[[0,0],[8.5,0],[8.5,6],[0,6]]]};
  const browser = await puppeteer.launch({executablePath:process.env.CHROME_PATH ||
    'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless:true,
    args:['--no-sandbox','--use-gl=angle','--use-angle=d3d11','--enable-webgl']});
  const checks=[],requests=[],errors=[];
  let release, available=true, fail=false;
  try {
    const page=await browser.newPage();await page.setViewport({width:1600,height:1000});
    page.on('pageerror',error=>errors.push(error.message));
    await page.setRequestInterception(true);
    page.on('request',request=>{
      const url=new URL(request.url());
      const respond=data=>request.respond({status:200,contentType:'application/json',body:JSON.stringify(data)});
      if(url.pathname==='/predict/floorplan')return respond(analysis);
      if(url.pathname==='/furniture/custom-library')return respond({});
      if(url.pathname==='/facade/models')return respond({models:[{id:'pix2pix',available:true,resolution:256},
        {id:'v3',available,resolution:512,reason:available?undefined:'Install V3 weights with the setup script.'}]});
      if(url.pathname==='/facade/generate'){
        const payload=JSON.parse(request.postData());requests.push(payload);
        release=()=>fail?request.respond({status:503,contentType:'application/json',body:JSON.stringify({detail:'V3 needs more free GPU memory'})}):
          respond({...recorded[payload.model],wall_id:payload.wall_id,style:payload.style});
        return;
      }
      request.continue();
    });
    const clickText=async text=>{
      const handle=await page.evaluateHandle(text=>[...document.querySelectorAll('button')].find(b=>b.textContent.includes(text)),text);
      assert.ok(handle.asElement(),`Missing button: ${text}`);await handle.asElement().click();await handle.dispose();
    };
    const openFacades=async()=>{
      await page.click('[data-testid=nav-generative]');await page.click('[data-testid=studio-facade]');
      await page.waitForSelector('[name=facade-model]');
    };
    const waitRequest=async count=>{
      const deadline=Date.now()+10000;
      while(requests.length<count && Date.now()<deadline)await new Promise(r=>setTimeout(r,50));
      assert.equal(requests.length,count,'Expected facade request');
    };
    await page.goto('http://127.0.0.1:3000/#studio',{waitUntil:'networkidle0'});
    await (await page.$('input[aria-label="Upload floorplan"]')).uploadFile(path.join(output,'layout.png'));
    await page.waitForSelector('.viewer-panel canvas');
    await openFacades();
    assert.ok(await page.$eval('[name=facade-model][value=pix2pix]',e=>e.checked));
    checks.push('Original Pix2Pix is the default model.');
    await page.click('[name=facade-model][value=v3]');
    await page.waitForFunction(()=>!document.querySelector('[data-testid=generate-facade]').disabled);
    await page.click('[data-testid=generate-facade]');
    await page.waitForFunction(()=>document.querySelector('[data-testid=generate-facade]').getAttribute('aria-busy')==='true');
    assert.ok(await page.$eval('[name=facade-model][value=pix2pix]',e=>e.matches(':disabled')));
    await page.click('[data-testid=nav-floorplan]');
    await openFacades();
    assert.ok(await page.$eval('[name=facade-model][value=v3]',e=>e.checked));
    assert.ok(await page.$eval('[data-testid=generate-facade]',e=>e.disabled));
    await page.click('[data-testid=nav-floorplan]');
    assert.ok(release);await release();await openFacades();
    await page.waitForSelector('[data-testid=apply-facade]');
    assert.equal(requests[0].model,'v3');assert.equal(requests[0].style,null);
    assert.equal(requests[0].wall.openings.length,3,'Detected openings must reach the selected facade model');
    assert.ok(await page.evaluate(()=>document.body.textContent.includes('Kaggle V3 · 512px')));
    checks.push('V3 request and preview survive navigation while pending; controls prevent duplicate generation.');
    await page.screenshot({path:path.join(output,'studio-v3-desktop.png'),fullPage:true});
    await page.click('[data-testid=apply-facade]');
    await clickText('View this wall in 3D');
    await page.waitForSelector('.viewer-panel canvas');
    await new Promise(r=>setTimeout(r,1200));
    await page.screenshot({path:path.join(output,'house-v3-applied.png'),fullPage:true});
    checks.push('Actual 512px V3 texture applies to the selected wall and renders in the Three.js house.');
    await openFacades();
    assert.ok(await page.evaluate(()=>document.body.textContent.includes('Applied to this wall.')));
    await page.click('[name=facade-model][value=pix2pix]');
    assert.equal(await page.$('[data-testid=apply-facade]'),null);
    assert.ok(!(await page.evaluate(()=>document.body.textContent.includes('Kaggle V3 · 512px'))));
    await page.click('[data-testid=generate-facade]');
    await waitRequest(2);
    await release();await page.waitForSelector('[data-testid=apply-facade]');
    assert.equal(requests[1].model,'pix2pix');
    assert.ok(await page.evaluate(()=>document.body.textContent.includes('Pix2Pix · 256px')));
    checks.push('Switching models sends Pix2Pix explicitly and never mislabels the earlier V3 preview.');
    await page.click('[name=facade-model][value=v3]');
    assert.ok(await page.evaluate(()=>document.body.textContent.includes('Applied to this wall.')));
    fail=true;await page.click('[data-testid=generate-facade]');
    await waitRequest(3);
    await release();await page.waitForFunction(()=>document.body.textContent.includes('V3 needs more free GPU memory'));
    assert.equal(requests.length,3);assert.equal(requests[2].model,'v3');
    assert.ok(await page.evaluate(()=>document.body.textContent.includes('Applied to this wall.')));
    checks.push('A V3 error is visible, keeps the applied facade and does not fall back to Pix2Pix.');
    await page.setViewport({width:390,height:844});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
    await page.screenshot({path:path.join(output,'studio-v3-mobile.png'),fullPage:true});
    checks.push('Model selection fits a 390px viewport.');
    available=false;await page.click('[data-testid=nav-floorplan]');await openFacades();
    await page.waitForFunction(()=>document.body.textContent.includes('Install V3 weights with the setup script.'));
    assert.ok(await page.$eval('[data-testid=generate-facade]',e=>e.disabled));
    await page.click('[name=facade-model][value=pix2pix]');
    assert.equal(await page.$eval('[data-testid=generate-facade]',e=>e.disabled),false);
    checks.push('Missing optional V3 weights disable V3 generation with setup guidance while Pix2Pix stays usable.');
    assert.deepEqual(errors,[]);
    const report={checks,modelsSent:requests.map(r=>r.model),errors,
      images:'Recorded real local API outputs; floorplan analysis and responses are network fixtures.'};
    fs.writeFileSync(path.join(output,'browser-verification.json'),JSON.stringify(report,null,2));
    console.log(JSON.stringify(report));
  }finally{await browser.close();}
}
main().catch(error=>{console.error(error);process.exitCode=1;});

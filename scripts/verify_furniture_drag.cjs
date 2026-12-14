// Real Viewer3D interactions with deterministic geometry; no ML services needed.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const puppeteer=require('../frontend/node_modules/puppeteer-core');

async function main(){
  const root=path.resolve(__dirname,'..'),fixture=path.join(root,'frontend/tmp/furniture-drag'),output=path.join(root,'outputs/furniture-drag');
  fs.mkdirSync(fixture,{recursive:true});fs.mkdirSync(output,{recursive:true});
  const customAsset='data:model/gltf-binary;base64,'+fs.readFileSync(path.join(root,'frontend/public/models/furniture/dining_chair.glb')).toString('base64');
  fs.writeFileSync(path.join(fixture,'index.html'),'<html><body><div id="root"></div><script type="module" src="./harness.jsx"></script></body></html>');
  fs.writeFileSync(path.join(fixture,'harness.jsx'),`
import React,{useState,useRef} from 'react';import {createRoot} from 'react-dom/client';
import Viewer3D from '/src/components/Viewer3D.jsx';import {wallStrip} from '/src/geometry/houseGeometry.js';
import {applyFurnitureMove} from '/src/geometry/furniturePlacement.js';
import '/src/index.css';import '/src/workspace.css';
const ring=[[1,1],[9,1],[9,7],[1,7]];
const walls=ring.map((a,i)=>({id:'wall_'+i,axis_meters:[a,ring[(i+1)%4]],polygon_meters:wallStrip(a,ring[(i+1)%4],.22),is_exterior:true,height_m:2.5,openings:[]}));
walls.push({id:'partition',axis_meters:[[5,1],[5,7]],polygon_meters:wallStrip([5,1],[5,7],.18),height_m:2.5,openings:[]});
const rooms=[{id:'left',room_type:'Living Room',surface_m2:22,polygon_meters:[[1.12,1.12],[4.91,1.12],[4.91,6.88],[1.12,6.88]]},
 {id:'right',room_type:'Bedroom',surface_m2:22,polygon_meters:[[5.09,1.12],[8.88,1.12],[8.88,6.88],[5.09,6.88]]}];
const basic={walls,rooms,doors:[],windows:[],envelope:[ring]};
const piece=(id,position)=>({item_id:id,catalog_id:'chair',name:'Chair',category:'dining_chair',shape:'slat-back',dimensions_m:[.6,.6,.9],scale:[1,1,1],rotation_deg:0,position_m:position,glb:'/models/furniture/dining_chair.glb',placement_rule:'center'});
const design=items=>({preset:'warm_wood',is_valid:true,items,metadata:{}});
const initial={left:design([piece('chair',[2.5,3]),{...piece('table',[3.4,5.2]),category:'coffee_table',shape:'rounded-rectangle',dimensions_m:[1.1,.8,.55]}]),
 right:{...design([piece('chair',[7.4,3]),{...piece('custom',[7,5]),source:'custom',shape:undefined,glb:${JSON.stringify(customAsset)},dimensions_m:[.55,.55,.8]}]),preset:'tailored_classic'}};
function upperLayout(){
 const shift=p=>[p[0]+12,p[1]];
 return {...basic,storeys:[{id:'g',label:'Ground',height:2.5,elevation:0,offset:[0,0],envelope:[ring]},
  {id:'u',label:'Upper',height:2.5,elevation:2.5,offset:[-12,0],envelope:[ring.map(shift)]}],
  rooms:[...rooms.map(r=>({...r,level_id:'g'})),...rooms.map(r=>({...r,id:r.id+'_u',level_id:'u',polygon_meters:r.polygon_meters.map(shift)}))],
  walls:[...walls.map(w=>({...w,level_id:'g'})),...walls.map(w=>({...w,id:w.id+'_u',level_id:'u',axis_meters:w.axis_meters.map(shift),polygon_meters:w.polygon_meters.map(shift)}))]};
}
function Harness(){
 const [layout,setLayout]=useState(basic),[data,setData]=useState(initial),[shown,setShown]=useState(true);
 const stats=useRef({moves:0,selections:0});
 window.__dragTest={data,stats:stats.current,hide:()=>setShown(false),show:()=>setShown(true),
  upper:()=>{setLayout(upperLayout());setData({left_u:design([piece('chair',[14.5,3])])})},
  regenerate:()=>setData(v=>({...v,left:{...v.left,items:v.left.items.map(i=>({...i}))}}))};
 return <div className="viewport-deck" style={{height:'100dvh',padding:12,display:'flex'}}>
 {shown&&<Viewer3D layout={layout} furnishingData={data} onSelectFurniture={()=>stats.current.selections++}
  onMoveFurniture={move=>{const result=applyFurnitureMove(layout,data,move);if(!result.valid)return false;stats.current.moves++;setData(result.furnishings);return true}}/>}
 </div>;
}
createRoot(document.getElementById('root')).render(<React.StrictMode><Harness/></React.StrictMode>);
`);
  const browser=await puppeteer.launch({executablePath:process.env.CHROME_PATH||'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
    headless:true,args:['--no-sandbox','--use-angle=d3d11','--enable-webgl']});
  const checks=[],errors=[];
  let page;
  try{
    page=await browser.newPage();await page.setViewport({width:1380,height:980,hasTouch:true});
    page.on('pageerror',error=>errors.push(error.message));
    page.on('console',message=>{if(message.type()==='error'&&message.text().includes('Failed to load furniture asset'))errors.push(message.text())});
    await page.goto((process.env.ARCHIGEN_VIEWER_URL||'http://127.0.0.1:3000')+'/tmp/furniture-drag/',{waitUntil:'networkidle0'});
    const pause=ms=>new Promise(r=>setTimeout(r,ms));
    const ready=()=>page.waitForFunction(()=>window.__ARCHIGEN_VIEWER__?.scene.getObjectByName('furnitureGroup')?.children.length>0);
    const top=async()=>{await page.click('button[title="Top-Down Plan View"]');await pause(180)};
    const state=()=>page.evaluate(()=>({data:window.__dragTest.data,stats:{...window.__dragTest.stats}}));
    const camera=()=>page.evaluate(()=>({position:window.__ARCHIGEN_VIEWER__.camera.position.toArray(),target:window.__ARCHIGEN_VIEWER__.controls.target.toArray()}));
    const controlsEnabled=()=>page.evaluate(()=>window.__ARCHIGEN_VIEWER__.controls.enabled);
    const objectPoint=(roomId,itemId,delta=[0,0])=>page.evaluate(({roomId,itemId,delta})=>{
      const {scene,camera,renderer}=window.__ARCHIGEN_VIEWER__,T=window.THREE;
      const model=scene.getObjectByName('furnitureGroup').children.find(o=>o.userData.roomId===roomId&&o.userData.itemId===itemId);
      if(!model)throw Error('Missing fixture item '+roomId+'/'+itemId);
      const center=new T.Box3().setFromObject(model).getCenter(new T.Vector3()).project(camera);
      const ray=new T.Raycaster();ray.setFromCamera(new T.Vector2(center.x,center.y),camera);
      const hit=ray.intersectObject(model,true)[0];if(!hit)throw Error('No surface under item center');
      const point=hit.point.clone();point.x+=delta[0];point.z+=delta[1];point.project(camera);
      const r=renderer.domElement.getBoundingClientRect();
      return {x:r.x+(point.x+1)*r.width/2,y:r.y+(1-point.y)*r.height/2,baseY:model.position.y};
    },{roomId,itemId,delta});
    const drag=async(room,id,delta,{cancel=false}={})=>{
      const start=await objectPoint(room,id),end=await objectPoint(room,id,delta);
      await page.mouse.move(start.x,start.y);await page.mouse.down();
      await page.mouse.move(end.x,end.y,{steps:14});await pause(120);
      if(cancel)await page.keyboard.press('Escape');
      await page.mouse.up();await pause(300);return {start,end};
    };
    await ready();await page.waitForFunction(()=>window.__ARCHIGEN_VIEWER__.scene.getObjectByName('furnitureGroup').children.length===4);await top();
    let p=await objectPoint('left','chair');await page.mouse.click(p.x,p.y);await pause(80);
    assert.equal((await state()).stats.selections,1);assert.ok(await controlsEnabled());
    checks.push('Stationary furniture click opens customization and restores camera controls.');

    const beforeCamera=await camera();await drag('left','chair',[1,0]);let s=await state();
    assert.equal(s.stats.moves,1);assert.equal(s.stats.selections,1);
    let moved=s.data.left.items.find(i=>i.item_id==='chair');
    assert.ok(Math.abs(moved.position_m[0]-3.5)<.04 && Math.abs(moved.position_m[1]-3)<.04);
    assert.deepEqual(await camera(),beforeCamera);assert.ok(await controlsEnabled());
    checks.push('Dragging moves a piece on the floor, commits position and never pans the camera or opens its catalog.');

    let saved=JSON.stringify((await state()).data);await drag('left','chair',[1.5,0]);
    assert.equal(JSON.stringify((await state()).data),saved);assert.ok(await controlsEnabled());
    assert.match(await page.$eval('[role="status"]',el=>el.textContent),/wall/);
    await drag('left','chair',[-5,0]);assert.equal(JSON.stringify((await state()).data),saved);
    await drag('left','chair',[-.1,2.2]);assert.equal(JSON.stringify((await state()).data),saved);
    checks.push('Wall intersections, off-floor drops and furniture overlaps revert without altering saved data.');

    await drag('left','chair',[-.7,.7],{cancel:true});assert.equal(JSON.stringify((await state()).data),saved);
    assert.ok(await controlsEnabled());
    // Cancel a second move through lost window focus.
    p=await objectPoint('left','chair');let end=await objectPoint('left','chair',[-.5,.5]);
    await page.mouse.move(p.x,p.y);await page.mouse.down();await page.mouse.move(end.x,end.y,{steps:8});
    await page.evaluate(()=>window.dispatchEvent(new Event('blur')));await page.mouse.up();await pause(100);
    assert.equal(JSON.stringify((await state()).data),saved);assert.ok(await controlsEnabled());
    checks.push('Escape and window blur cancel the preview and restore camera navigation.');

    await drag('left','chair',[2.8,0]);s=await state();
    assert.equal(s.stats.moves,2);assert.equal(s.data.left.items.length,1);
    moved=s.data.right.items.find(i=>i.item_id==='chair_moved_1');
    assert.ok(moved && Math.abs(moved.position_m[0]-6.3)<.05);assert.equal(moved.finish,'warm_wood');
    assert.ok(s.data.right.metadata.manual_placement);assert.equal(s.data.right.validation,null);
    checks.push('Cross-room dragging reassigns ownership, resolves duplicate IDs and preserves the original finish.');

    const persisted=moved.position_m;
    await page.evaluate(()=>window.__dragTest.hide());await pause(100);await page.evaluate(()=>window.__dragTest.show());await ready();await top();
    const restored=await page.evaluate(()=>window.__dragTest.data.right.items.find(i=>i.item_id==='chair_moved_1').position_m);
    assert.deepEqual(restored,persisted);
    checks.push('Saved furniture positions survive unmount/remount when switching views.');

    await page.waitForFunction(()=>window.__ARCHIGEN_VIEWER__.scene.getObjectByName('furnitureGroup').children.some(o=>o.userData.itemId==='custom'));
    assert.ok(await page.evaluate(()=>window.__ARCHIGEN_VIEWER__.scene.getObjectByName('furnitureGroup').children.find(o=>o.userData.itemId==='custom').isGroup),'Custom GLB must load, not a fallback box');
    await drag('right','custom',[.7,.4]);s=await state();const custom=s.data.right.items.find(i=>i.item_id==='custom');
    assert.equal(s.stats.moves,3);assert.ok(Math.abs(custom.position_m[0]-7.7)<.05);
    assert.equal(custom.source,'custom');assert.equal(custom.finish,undefined);
    checks.push('The custom-asset loading path supports dragging while retaining its original appearance.');
    await page.screenshot({path:path.join(output,'furniture-moved.png'),fullPage:true});

    // Registered upper floor: local source coordinates differ by 12 m from scene coordinates.
    await page.evaluate(()=>window.__dragTest.upper());await pause(300);
    await page.select('select[aria-label="Visible building levels"]','u');await ready();await top();
    p=await objectPoint('left_u','chair');assert.ok(Math.abs(p.baseY-2.52)<1e-5);
    await drag('left_u','chair',[.9,.6]);s=await state();moved=s.data.left_u.items[0];
    assert.ok(Math.abs(moved.position_m[0]-15.4)<.04 && Math.abs(moved.position_m[1]-3.6)<.04);
    assert.ok(Math.abs((await objectPoint('left_u','chair')).baseY-2.52)<1e-5);
    checks.push('Upper-floor dragging preserves elevation and converts registered scene offsets back to original plan coordinates.');

    // Pointer cancellation cannot commit an unfinished drag.
    saved=JSON.stringify((await state()).data);
    p=await objectPoint('left_u','chair');end=await objectPoint('left_u','chair',[.3,.4]);
    await page.mouse.move(p.x,p.y);await page.mouse.down();await page.mouse.move(end.x,end.y,{steps:8});
    await page.$eval('.viewer-panel canvas',el=>el.dispatchEvent(new PointerEvent('pointercancel',{pointerId:1,bubbles:true})));
    await page.mouse.up();await pause(100);assert.equal(JSON.stringify((await state()).data),saved);assert.ok(await controlsEnabled());
    checks.push('Pointer cancellation leaves saved positions unchanged and restores controls.');

    // Touch uses the exact same placement path rather than camera pan.
    p=await objectPoint('left_u','chair');end=await objectPoint('left_u','chair',[-.5,.5]);
    const client=await page.createCDPSession();
    await client.send('Input.dispatchTouchEvent',{type:'touchStart',touchPoints:[{x:p.x,y:p.y,id:1}]});
    await client.send('Input.dispatchTouchEvent',{type:'touchMove',touchPoints:[{x:end.x,y:end.y,id:1}]});
    await client.send('Input.dispatchTouchEvent',{type:'touchEnd',touchPoints:[]});await pause(250);
    assert.equal((await state()).stats.moves,5);assert.ok(await controlsEnabled());
    checks.push('Touch dragging also commits furniture moves.');
    assert.deepEqual(errors,[]);
    fs.writeFileSync(path.join(output,'verification.json'),JSON.stringify({checks,errors,fixture:'Actual Viewer3D, generated shape geometry and bundled GLB through custom asset path; no neural generation.'},null,2));
    console.log(JSON.stringify({checks,errors},null,2));
  }catch(error){if(page)await page.screenshot({path:path.join(output,'failure.png'),fullPage:true});throw error}
  finally{await browser.close()}
}
main().catch(error=>{console.error(error);process.exitCode=1});

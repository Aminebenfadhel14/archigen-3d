// Exercise the actual 2D/3D components in a browser. Requires Vite :3000 only.
// Fixtures and screenshots stay in ignored tmp/outputs; no model inference runs.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const puppeteer = require('../frontend/node_modules/puppeteer-core');

async function main() {
  const root = path.resolve(__dirname, '..');
  const fixture = path.join(root, 'frontend/tmp/view-navigation');
  const output = path.join(root, 'outputs/view-navigation');
  fs.mkdirSync(fixture, { recursive: true }); fs.mkdirSync(output, { recursive: true });
  fs.writeFileSync(path.join(fixture, 'index.html'), '<html><head><meta name="viewport" content="width=device-width, initial-scale=1"></head><body><div id="root"></div><script type="module" src="./harness.jsx"></script></body></html>');
  fs.writeFileSync(path.join(fixture, 'harness.jsx'), `
import React, {useRef, useState} from 'react';
import {createRoot} from 'react-dom/client';
import Viewer3D from '/src/components/Viewer3D.jsx';
import Floorplan2DCanvas from '/src/components/Floorplan2DCanvas.jsx';
import {wallStrip} from '/src/geometry/houseGeometry.js';
import '/src/index.css'; import '/src/workspace.css';
const ring=[[1,1],[9,1],[9,7],[1,7]];
const walls=ring.map((a,i)=>({id:'wall_'+i,axis_meters:[a,ring[(i+1)%4]],
 polygon_meters:wallStrip(a,ring[(i+1)%4],.22),is_exterior:true,height_m:2.5,openings:[]}));
walls.push({id:'partition',axis_meters:[[5,1],[5,7]],polygon_meters:wallStrip([5,1],[5,7],.18),height_m:2.5,openings:[]});
const initial={metadata:{canvas_size:[512,440],scale_meters_per_pixel:.02},walls,doors:[],windows:[],envelope:[ring],
 rooms:[{id:'living',room_type:'Living Room',surface_m2:22,confidence:.85,polygon_meters:[[1.12,1.12],[4.91,1.12],[4.91,6.88],[1.12,6.88]]},
 {id:'bedroom',room_type:'Bedroom',surface_m2:22,confidence:.9,polygon_meters:[[5.09,1.12],[8.88,1.12],[8.88,6.88],[5.09,6.88]]}]};
function Harness(){
 const [layout,setLayout]=useState(initial),[calibrating,setCalibrating]=useState(false),[selected,setSelected]=useState(null),[show,setShow]=useState(true);
 const stats=useRef({selections2D:0,selections3D:0,updates:0});
 window.__navigationTest={stats:stats.current,layout,hide3D:()=>setShow(false)};
 return <div className="viewport-deck is-split" style={{height:'100dvh',display:'flex',padding:12,background:'#eeeee7'}}>
 <Floorplan2DCanvas layout={layout} isSplit selectedRoom={selected} isCalibrating={calibrating} setIsCalibrating={setCalibrating}
  onSelectRoom={room=>{stats.current.selections2D++;setSelected(room)}}
  onUpdateLayout={next=>{stats.current.updates++;setLayout(next)}} onSelectFrontWall={()=>{}} />
 {show&&<Viewer3D layout={layout} selectedRoom={selected} isSplit onSelectRoom={room=>{stats.current.selections3D++;setSelected(room)}}/>}
 </div>;
}
createRoot(document.getElementById('root')).render(<React.StrictMode><Harness/></React.StrictMode>);
`);
  const browser = await puppeteer.launch({
    executablePath: process.env.CHROME_PATH || 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
    headless: true, args: ['--no-sandbox', '--use-angle=d3d11', '--enable-webgl'],
  });
  const checks = [], errors = [];
  try {
    const page = await browser.newPage();
    await page.setViewport({ width: 1500, height: 960, hasTouch: true });
    page.on('pageerror', error => errors.push(error.message));
    await page.goto((process.env.ARCHIGEN_VIEWER_URL || 'http://127.0.0.1:3000') + '/tmp/view-navigation/', { waitUntil: 'networkidle0' });
    await page.waitForFunction(() => window.__ARCHIGEN_VIEWER__?.scene.children.some(object => object.userData.isBuildingMesh));
    const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
    const camera = () => page.evaluate(() => {
      const {camera:c,controls:k}=window.__ARCHIGEN_VIEWER__;
      return {position:c.position.toArray(),target:k.target.toArray(),theta:k.getAzimuthalAngle(),phi:k.getPolarAngle(),up:c.up.toArray()};
    });
    const transform = () => page.$eval('[data-testid="plan-transform"]', el => {
      const m=new DOMMatrix(getComputedStyle(el).transform);
      return {x:m.m41,y:m.m42,angle:Math.atan2(m.m12,m.m11),scale:Math.hypot(m.m11,m.m12)};
    });
    const point2D = (x,y) => page.$eval('[data-testid="plan-transform"] > svg', (el,p) => {
      const v=new DOMPoint(...p).matrixTransform(el.getScreenCTM());return {x:v.x,y:v.y};
    }, [x,y]);
    const hold = async (selector, ms=500) => {
      const el=await page.$(selector),b=await el.boundingBox();
      await page.mouse.move(b.x+b.width/2,b.y+b.height/2);await page.mouse.down();await pause(ms);await page.mouse.up();await pause(80);
    };
    const rotate2D='button[aria-label="Rotate right — 2D plan"]';
    const rotate3D='button[aria-label="Rotate right — 3D house"]';

    // A normal room click works; a drag starting over that room must not select.
    let p=await point2D(130,230);
    await page.mouse.click(p.x,p.y);await pause(100);
    assert.equal(await page.evaluate(()=>window.__navigationTest.stats.selections2D),1);
    let before=await transform();
    await page.mouse.move(p.x,p.y);await page.mouse.down();await page.mouse.move(p.x+74,p.y+37,{steps:8});await page.mouse.up();await pause(100);
    let after=await transform();
    assert.ok(Math.abs(after.x-before.x-74)<2 && Math.abs(after.y-before.y-37)<2);
    assert.equal(await page.evaluate(()=>window.__navigationTest.stats.selections2D),1);
    checks.push('2D: left-drag over a room pans; a stationary room click selects; drag never selects.');

    await page.mouse.move(p.x+40,p.y+20);await page.mouse.wheel({deltaY:-120});await pause(80);
    assert.ok((await transform()).scale>before.scale);
    checks.push('2D: the mouse wheel zooms the plan without scrolling the page.');

    await hold(rotate2D,500);const turned=await transform();
    assert.ok(turned.angle>.15);await pause(250);
    assert.ok(Math.abs((await transform()).angle-turned.angle)<1e-5);
    await hold(rotate2D,800);assert.ok((await transform()).angle>turned.angle+.25);
    checks.push('2D: holding rotates continuously; longer holds rotate further; release stops immediately.');

    // Capture keeps a hold alive outside the button and stops it on release.
    let b=await (await page.$(rotate2D)).boundingBox();
    await page.mouse.move(b.x+b.width/2,b.y+b.height/2);await page.mouse.down();
    await page.mouse.move(b.x-120,b.y+120,{steps:4});await pause(200);await page.mouse.up();await pause(50);
    const stopped=await transform();await pause(180);assert.ok(Math.abs((await transform()).angle-stopped.angle)<1e-5);
    await page.focus(rotate2D);await page.keyboard.down('Space');await pause(250);await page.keyboard.up('Space');
    await pause(70);const keyStopped=await transform();await pause(180);assert.ok(Math.abs((await transform()).angle-keyStopped.angle)<1e-5);
    checks.push('2D: release outside the button and keyboard Space release both stop rotation.');

    // Edit coordinates must include CSS rotation, zoom and pan.
    await page.click('button[title="Zoom In (+)"]');
    await page.click('button[title="Click on canvas or wall to insert a door"]');
    p=await point2D(150,230);await page.mouse.click(p.x,p.y);await pause(100);
    const door=await page.evaluate(()=>window.__navigationTest.layout.doors.at(-1));
    // MouseEvent client coordinates round to CSS pixels; allow one 2 cm plan pixel.
    assert.ok(Math.abs(door.position_meters[0]-3)<=.020001 && Math.abs(door.position_meters[1]-4.6)<=.020001);
    assert.equal(await page.evaluate(()=>window.__navigationTest.stats.updates),1);
    await page.click('button[aria-label="Reset view — 2D plan"]');
    assert.deepEqual(await transform(),{x:0,y:0,angle:0,scale:1});
    await page.click('button[title="Inspect / Select Front Wall"]');
    checks.push('2D: door editing stays aligned after pan/zoom/rotation; reset restores the original view.');

    // A stationary 3D floor click still selects a room with the new pan mapping.
    await page.click('button[title="Top-Down Plan View"]');await pause(100);
    const floorPoint=await page.evaluate(()=>{
      const {scene,camera,renderer}=window.__ARCHIGEN_VIEWER__;
      let floor;scene.traverse(o=>{if(o.userData.isFloorMesh&&o.userData.room?.id==='bedroom')floor=o;});
      const p=new window.THREE.Box3().setFromObject(floor).getCenter(new window.THREE.Vector3()).project(camera);
      const r=renderer.domElement.getBoundingClientRect();return {x:r.left+(p.x+1)*r.width/2,y:r.top+(1-p.y)*r.height/2};
    });
    const selectionBefore=await page.evaluate(()=>window.__navigationTest.stats.selections3D);
    await page.mouse.click(floorPoint.x,floorPoint.y);await pause(100);
    assert.equal(await page.evaluate(()=>window.__navigationTest.stats.selections3D),selectionBefore+1);
    checks.push('3D: stationary clicks still select a room.');

    // 3D: a mouse drag translates camera and target, preserving viewing direction.
    await page.click('button[aria-label="Reset view — 3D house"]');await pause(500);
    before=await camera();
    b=await (await page.$('.viewer-panel canvas')).boundingBox();
    const x=b.x+b.width*.42,y=b.y+b.height*.65;
    const count=await page.evaluate(()=>window.__navigationTest.stats.selections3D);
    await page.mouse.move(x,y);await page.mouse.down();await page.mouse.move(x+85,y+40,{steps:10});await page.mouse.up();await pause(700);
    after=await camera();
    assert.ok(Math.hypot(...after.target.map((v,i)=>v-before.target[i]))>.1);
    assert.ok(Math.abs(after.theta-before.theta)<.001 && Math.abs(after.phi-before.phi)<.001);
    assert.equal(await page.evaluate(()=>window.__navigationTest.stats.selections3D),count);
    checks.push('3D: left-drag pans camera/target without orbiting or selecting a room.');

    const cameraDistance=c=>Math.hypot(...c.position.map((v,i)=>v-c.target[i]));
    before=await camera();await page.mouse.move(x,y);await page.mouse.wheel({deltaY:-100});await pause(350);
    assert.ok(cameraDistance(await camera())<cameraDistance(before));
    // Dragging back to the start is still a drag, never a click.
    await page.mouse.move(x,y);await page.mouse.down();await page.mouse.move(x+40,y+20,{steps:4});await page.mouse.move(x,y,{steps:4});await page.mouse.up();await pause(350);
    assert.equal(await page.evaluate(()=>window.__navigationTest.stats.selections3D),count);
    checks.push('3D: wheel zoom works; returning a drag to its start never selects a room.');

    before=await camera();await hold(rotate3D,550);after=await camera();
    assert.ok(Math.abs(after.theta-before.theta)>.2);
    await pause(200);assert.ok(Math.abs((await camera()).theta-after.theta)<1e-5);
    before=after;await hold('button[aria-label="Tilt up — 3D house"]',300);after=await camera();
    assert.ok(after.phi<before.phi-.1);
    checks.push('3D: held rotate/tilt controls move the camera and stop on release.');

    // Cancellation and blur must never leave a latched continuous rotation.
    b=await (await page.$(rotate3D)).boundingBox();
    await page.mouse.move(b.x+15,b.y+15);await page.mouse.down();await pause(100);
    await page.evaluate(()=>window.dispatchEvent(new Event('blur')));await page.mouse.up();
    const blurStopped=await camera();await pause(180);assert.ok(Math.abs((await camera()).theta-blurStopped.theta)<1e-5);
    await page.click('button[title="Top-Down Plan View"]');await pause(80);
    before=await camera();await hold(rotate3D,300);after=await camera();
    assert.ok(Math.hypot(...after.up.map((v,i)=>v-before.up[i]))>.1);
    assert.ok(after.phi<.002);
    checks.push('3D: blur cancels a hold; rotation also works in the overhead preset.');

    b=await (await page.$(rotate3D)).boundingBox();await page.mouse.move(b.x+15,b.y+15);await page.mouse.down();await pause(100);
    await page.$eval(rotate3D,el=>el.dispatchEvent(new PointerEvent('pointercancel',{pointerId:1,bubbles:true})));
    await page.mouse.up();const cancelled=await camera();await pause(200);
    assert.ok(Math.hypot(...(await camera()).up.map((v,i)=>v-cancelled.up[i]))<1e-5);
    checks.push('Pointer cancellation stops a held rotation.');

    // Touch panning uses the same navigation rather than the old orbit gesture.
    await page.click('button[aria-label="Reset view — 3D house"]');await pause(400);
    before=await camera();b=await (await page.$('.viewer-panel canvas')).boundingBox();
    const client=await page.createCDPSession();
    const touch={x:b.x+b.width*.35,y:b.y+b.height*.7,id:1};
    await client.send('Input.dispatchTouchEvent',{type:'touchStart',touchPoints:[touch]});
    await client.send('Input.dispatchTouchEvent',{type:'touchMove',touchPoints:[{...touch,x:touch.x+60,y:touch.y+20}]});
    await client.send('Input.dispatchTouchEvent',{type:'touchEnd',touchPoints:[]});await pause(700);
    after=await camera();assert.ok(Math.hypot(...after.target.map((v,i)=>v-before.target[i]))>.1);
    assert.ok(Math.abs(after.theta-before.theta)<.001);
    checks.push('3D: one-finger touch dragging pans without orbiting.');

    await page.screenshot({path:path.join(output,'navigation-desktop.png'),fullPage:true});
    // Unmount during a hold must cancel its RAF callback and its controls.
    b=await (await page.$(rotate3D)).boundingBox();await page.mouse.move(b.x+15,b.y+15);await page.mouse.down();await pause(80);
    await page.evaluate(()=>window.__navigationTest.hide3D());await pause(100);
    const unmounted=await camera();await page.mouse.up();await pause(200);
    assert.deepEqual(await camera(),unmounted);
    checks.push('Unmount during a held rotation cancels animation and disposes controls.');
    assert.deepEqual(errors,[]);
    fs.writeFileSync(path.join(output,'verification.json'),JSON.stringify({checks,errors,fixture:'Actual components; deterministic layout; no ML calls.'},null,2));
    console.log(JSON.stringify({checks,errors},null,2));
  } finally { await browser.close(); }
}
main().catch(error=>{console.error(error);process.exitCode=1;});

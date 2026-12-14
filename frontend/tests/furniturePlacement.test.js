import test from 'node:test';
import assert from 'node:assert/strict';
import { applyFurnitureMove, checkFurniturePosition, createFurnitureMoveContext, furnitureFootprint } from '../src/geometry/furniturePlacement.js';

const ring=[[0,0],[8,0],[8,6],[0,6]];
const room=(id,polygon)=>({id,room_type:id,polygon_meters:polygon});
const chair=(id,position)=>({item_id:id,catalog_id:'chair',name:'Chair',category:'dining_chair',
  position_m:position,rotation_deg:0,dimensions_m:[.6,.6,.9],scale:[1,1,1],glb:'/chair.glb',placement_rule:'back_to_wall'});
const design=items=>({room_id:'left',preset:'warm_wood',seed:42,is_valid:true,items,
  validation:{is_valid:true,bfs_reachable:true},metadata:{layout_options:3}});
function fixture(){
  const layout={envelope:[ring],walls:[{id:'partition',axis_meters:[[4,0],[4,6]],polygon_meters:[[3.9,0],[4.1,0],[4.1,6],[3.9,6]]}],
    rooms:[room('left',[[0,0],[4,0],[4,6],[0,6]]),room('right',[[4,0],[8,0],[8,6],[4,6]])],doors:[],windows:[]};
  const furnishings={left:design([chair('chair',[1,2]),chair('other',[2.8,4])]),
    right:{...design([chair('chair',[6.5,4.5])]),preset:'tailored_classic'}};
  return {layout,furnishings};
}

test('furniture footprints follow the viewer rotation and translate existing planner polygons',()=>{
  const item={...chair('x',[2,2]),dimensions_m:[2,1,1],rotation_deg:90};
  const points=furnitureFootprint(item);
  assert.ok(Math.abs(Math.max(...points.map(p=>p[0]))-Math.min(...points.map(p=>p[0]))-1)<1e-8);
  assert.ok(Math.abs(Math.max(...points.map(p=>p[1]))-Math.min(...points.map(p=>p[1]))-2)<1e-8);
  item.footprint_polygon=points;
  assert.deepEqual(furnitureFootprint(item,[3,4]),points.map(([x,z])=>[x+1,z+2]));
});

test('manual moves reject walls, other pieces and floor edges; basic containment is not a route guarantee',()=>{
  const {layout,furnishings}=fixture(),context=createFurnitureMoveContext(layout,furnishings,'left','chair');
  assert.ok(checkFurniturePosition(context,[2,2]).valid);
  assert.match(checkFurniturePosition(context,[4,2]).reason,/wall/);
  assert.match(checkFurniturePosition(context,[2.8,4]).reason,/overlaps/);
  assert.match(checkFurniturePosition(context,[-.1,2]).reason,/floor/);
});

test('complete footprint containment preserves concave notches and interior floor voids',()=>{
  const {layout,furnishings}=fixture();
  const l=[[0,0],[8,0],[8,3],[3,3],[3,8],[0,8]];
  const concave={...layout,envelope:[l],walls:[],rooms:[room('left',l)]};
  assert.match(checkFurniturePosition(createFurnitureMoveContext(concave,furnishings,'left','chair'),[2.9,2.9]).reason,/floor/);
  const hole=[[3,3],[4,3],[4,4],[3,4]];
  const voidLayout={...layout,envelope:[{outer:ring,holes:[hole]}],walls:[],rooms:[room('left',ring)]};
  const large={left:design([{...chair('chair',[2.5,2.5]),dimensions_m:[5,5,1]}])};
  // All corners are on the slab; the interior still spans a hole.
  assert.match(checkFurniturePosition(createFurnitureMoveContext(voidLayout,large,'left','chair'),[2.5,2.5]).reason,/floor/);
});

test('door approaches remain clear and rugs may sit under furniture',()=>{
  const {layout,furnishings}=fixture();
  layout.doors=[{associated_wall:'partition',position_meters:[4,3],width_m:.9}];
  assert.match(checkFurniturePosition(createFurnitureMoveContext(layout,furnishings,'left','chair'),[3.3,3]).reason,/doorway/);
  furnishings.left.items[0]={...furnishings.left.items[0],category:'rug'};
  assert.ok(checkFurniturePosition(createFurnitureMoveContext(layout,furnishings,'left','chair'),[2.8,4]).valid);
  assert.ok(checkFurniturePosition(createFurnitureMoveContext(layout,furnishings,'left','chair'),[3.3,3]).valid);
});

test('a move updates data and footprints immutably and retires the old generated route validation',()=>{
  const {layout,furnishings}=fixture(),before=JSON.stringify(furnishings);
  const moved=applyFurnitureMove(layout,furnishings,{roomId:'left',itemId:'chair',position_m:[2,2]});
  assert.ok(moved.valid);assert.deepEqual(moved.furnishings.left.items[0].position_m,[2,2]);
  assert.equal(JSON.stringify(furnishings),before);
  assert.deepEqual(moved.furnishings.left.items[0].footprint_polygon,furnitureFootprint(furnishings.left.items[0],[2,2]));
  assert.equal(moved.furnishings.left.validation,null);
  assert.ok(moved.furnishings.left.metadata.manual_placement);
  assert.equal(moved.furnishings.left.items[0].placement_rule,'manual');
});

test('cross-room moves preserve model, shape, colours and finish while avoiding duplicate IDs',()=>{
  const {layout,furnishings}=fixture();
  furnishings.left.items[0]={...furnishings.left.items[0],shape:'slat-back',colors:{wood:'#123456'}};
  const moved=applyFurnitureMove(layout,furnishings,{roomId:'left',itemId:'chair',position_m:[6,2]});
  assert.ok(moved.valid);assert.equal(moved.roomId,'right');assert.equal(moved.itemId,'chair_moved_1');
  assert.equal(moved.furnishings.left.items.length,1);
  const item=moved.furnishings.right.items.at(-1);
  assert.equal(item.finish,'warm_wood');assert.equal(item.shape,'slat-back');assert.deepEqual(item.colors,{wood:'#123456'});
  assert.equal(item.glb,'/chair.glb');assert.ok(moved.furnishings.right.metadata.manual_placement);
});

test('custom assets keep their original appearance when moved into an unfurnished room',()=>{
  const {layout,furnishings}=fixture();delete furnishings.right;
  furnishings.left.items[0]={...furnishings.left.items[0],source:'custom'};
  const moved=applyFurnitureMove(layout,furnishings,{roomId:'left',itemId:'chair',position_m:[6,2]});
  assert.ok(moved.valid && moved.furnishings.right.is_valid);
  assert.equal(moved.furnishings.right.items[0].source,'custom');
  assert.equal(moved.furnishings.right.items[0].finish,undefined);
});

test('floor ownership isolates overlapping upper and lower plans and preserves registration offsets',()=>{
  const {layout}=fixture();
  layout.rooms=[{...room('ground',ring),level_id:'g'},{...room('upper',ring),level_id:'u'}];
  layout.walls=[];layout.storeys=[{id:'g',height:2.5,elevation:0,offset:[0,0],envelope:[ring]},
    {id:'u',height:2.5,elevation:2.5,offset:[-12,7],envelope:[ring]}];
  const furnishings={ground:design([chair('chair',[2,2])]),upper:design([chair('chair',[2,2])])};
  const context=createFurnitureMoveContext(layout,furnishings,'upper','chair');
  assert.deepEqual(context.level.offset,[-12,7]);assert.equal(context.level.elevation,2.5);
  assert.equal(checkFurniturePosition(context,[2.5,2]).roomId,'upper');
});

test('stale, no-op and invalid drops cannot overwrite the current room design',()=>{
  const {layout,furnishings}=fixture();
  for(const move of [{position_m:[1,2]},{position_m:[NaN,2]},{position_m:[-1,2]},
    {position_m:[2,2],expectedItem:{...furnishings.left.items[0]}}]) {
    const result=applyFurnitureMove(layout,furnishings,{roomId:'left',itemId:'chair',...move});
    assert.equal(result.valid,false);assert.equal(result.furnishings,furnishings);
  }
});

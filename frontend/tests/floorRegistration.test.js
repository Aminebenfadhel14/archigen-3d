import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createFloorRegistrationDraft, registerDrawingFloors, makeDrawingRegion,
  rescaleFloorRegistrationDraft, clearFloorRegistration } from '../src/geometry/floorRegistration.js';
import { buildingLevels, drawingLevelAt } from '../src/geometry/houseGeometry.js';

const rectangle = (x, z, width, depth) => [[x, z], [x + width, z], [x + width, z + depth], [x, z + depth]];
function sheet(count = 4) {
  const layout = { metadata: { scale_meters_per_pixel: .03 }, envelope: [], walls: [], rooms: [], doors: [], windows: [] };
  for (let index = 0; index < count; index++) {
    const x = index * 8;
    const door = { id: `d${index}`, associated_wall: `w${index}`, position_meters: [x + 2, .1], width_m: .9, height_m: 1.9 };
    layout.envelope.push(rectangle(x, 0, 6, 4));
    layout.walls.push({ id: `w${index}`, height_m: 2.5, polygon_meters: rectangle(x, 0, 6, .2), openings: [door] });
    layout.rooms.push({ id: `r${index}`, room_type: index % 2 ? 'Bedroom' : 'Living Room', confidence: .76,
      classification_source: 'adapted_model', polygon_meters: rectangle(x + .2, .2, 5.6, 3.6) });
    layout.doors.push(door);
  }
  return layout;
}
function threeFloors(layout) {
  const draft = createFloorRegistrationDraft(layout);
  draft.panels.slice(0, 3).forEach((panel, index) => { panel.floor = index; });
  return draft;
}

test('three non-sample floors stack by anchors and height; excluded building stays in sheet position', () => {
  const layout = sheet(), original = structuredClone(layout), draft = threeFloors(layout);
  assert.throws(() => registerDrawingFloors(layout, createFloorRegistrationDraft(layout)), /at least two/);
  draft.floors[0].height = 3;
  draft.floors[1].height = 2.6;
  draft.floors[2].label = 'Second floor';
  const result = registerDrawingFloors(layout, draft);
  const levels = buildingLevels(result);
  assert.deepEqual(levels.map(level => level.elevation), [0, 0, 3, 5.6]);
  assert.deepEqual(levels.find(level => level.id === 'floor_2').offset, [-16, 0]);
  assert.equal(levels.find(level => level.id === 'floor_2').label, 'Second floor');
  const separate = levels.find(level => level.detached);
  assert.deepEqual(separate.offset, [0, 0]);
  assert.equal(separate.rooms[0].id, 'r3');
  assert.ok(levels.every(level => level.rooms.length === 1 && level.doors.length === 1));
  assert.deepEqual(result.rooms.map(({ level_id, ...room }) => room), layout.rooms);
  assert.deepEqual(result.doors.map(({ level_id, ...door }) => door), layout.doors);
  assert.equal(result.walls[2].openings[0].level_id, 'floor_2');
  assert.deepEqual(layout, original, 'registration does not mutate model output');
});

test('draft can be reopened, rescaled and cleared without changing storey heights or leaving stale tags', () => {
  const layout = sheet(), draft = threeFloors(layout), result = registerDrawingFloors(layout, draft);
  const reopened = createFloorRegistrationDraft(result);
  reopened.panels[0].anchor[0] = 99;
  assert.notEqual(result.metadata.floor_registration.panels[0].anchor[0], 99);
  const resized = rescaleFloorRegistrationDraft(draft, 2);
  assert.deepEqual(resized.panels[2].anchor, [32, 0]);
  assert.equal(resized.floors[1].height, 2.5);
  const clear = clearFloorRegistration(result);
  assert.equal(clear.storeys, undefined);
  assert.equal(clear.metadata.floor_registration, undefined);
  assert.ok(clear.rooms.every(room => !('level_id' in room)));
  assert.ok(clear.walls.every(wall => wall.openings.every(opening => !('level_id' in opening))));
  assert.deepEqual(clear.rooms, layout.rooms);
});

test('a custom drawing region combines split wings and preserves detections outside assigned regions', () => {
  const layout = sheet(4), draft = createFloorRegistrationDraft(layout);
  const combined = makeDrawingRegion(layout, [-.1, -.1], [14.1, 4.1], 'custom_0');
  assert.equal(combined.polygons.length, 2);
  draft.panels = [combined, draft.panels[2]];
  draft.panels.forEach((panel, index) => { panel.floor = index; });
  const result = registerDrawingFloors(layout, draft), levels = buildingLevels(result);
  assert.equal(levels.find(level => level.id === 'floor_0').rooms.length, 2);
  assert.equal(levels.find(level => level.id === 'unassigned').rooms[0].id, 'r3');
  assert.ok(result.metadata.unassigned_feature_count > 0);
  assert.equal(result.rooms.length, 4);
});

test('ambiguous panels, duplicate floor assignments and a region cutting across a wall are rejected', () => {
  const layout = sheet(), draft = threeFloors(layout);
  draft.panels[1].floor = 0;
  assert.throws(() => registerDrawingFloors(layout, draft), /each floor to one drawing/);
  draft.panels[1].floor = 1;
  draft.panels.push({ ...draft.panels[0], id: 'duplicate', floor: null });
  assert.throws(() => registerDrawingFloors(layout, draft), /overlap/);
  draft.panels.pop();
  layout.walls.push({ id: 'crossing', polygon_meters: rectangle(5, .2, 4, .2), openings: [] });
  assert.throws(() => registerDrawingFloors(layout, draft), /boundary crosses/);
  layout.walls.pop();
  draft.panels[0].anchor = [-100, -100];
  assert.throws(() => registerDrawingFloors(layout, draft), /alignment point/);
});

test('a point in a concave notch belongs to the actual floor polygon, not another floor bounding box', () => {
  const layout = { storeys: [
    { id: 'L', envelope: [[[0, 0], [6, 0], [6, 2], [2, 2], [2, 6], [0, 6]]] },
    { id: 'other', envelope: [rectangle(3, 3, 2, 2)] },
  ] };
  assert.equal(drawingLevelAt(layout, [4, 4]).id, 'other');
  assert.equal(drawingLevelAt(layout, [1, 4]).id, 'L');
});

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { isBundledSampleUpload } from '../src/geometry/floorplanImport.js';
import { createSampleHouse, registerSampleFloorLevels } from '../src/geometry/sampleHousePlan.js';
import { buildingLevels, separateDrawingLevels } from '../src/geometry/houseGeometry.js';

test('sample registration follows file contents and rejects an unrelated plan with the same filename', async () => {
  const bytes = await readFile(new URL('../public/sample_floorplan.png', import.meta.url));
  assert.equal(await isBundledSampleUpload(new File([bytes], 'renamed-floorplan.png')), true);
  const otherImage = await readFile(new URL('../public/samples/furniture/chair.png', import.meta.url));
  assert.equal(await isBundledSampleUpload(new File([otherImage], 'sample_floorplan.png')), false);
});

test('registering sample panels stacks floors without replacing detected rooms, scores or walls', () => {
  const detection = separateDrawingLevels(createSampleHouse(.03));
  detection.metadata.source = 'model';
  detection.rooms = detection.rooms.map((room, index) => ({
    ...room, id: `detected_${index}`, room_type: 'Office', confidence: .6123, classification_source: 'model',
  }));
  const registered = registerSampleFloorLevels(detection);
  const [ground, upper] = buildingLevels(registered);
  assert.deepEqual(registered.storeys.map(level => level.label), ['Ground floor', 'Upper floor']);
  assert.equal(upper.elevation, ground.height);
  assert.equal(upper.floorVoids.length, 2);
  assert.equal(ground.floorVoids.length, 0);
  assert.ok(Math.abs(upper.offset[0]) > 5, 'translate the separate sheet panel over the ground floor');
  assert.deepEqual(registered.rooms.map(({ level_id, ...room }) => room), detection.rooms);
  assert.deepEqual(registered.walls.map(({ level_id, ...wall }) => wall), detection.walls);
  assert.deepEqual(registered.doors.map(({ level_id, ...door }) => door), detection.doors);
  assert.deepEqual(registered.windows.map(({ level_id, ...window }) => window), detection.windows);
  assert.equal(registered.metadata.source, 'model');
  assert.equal(registered.metadata.level_alignment_source, 'bundled_sample_registration');
});

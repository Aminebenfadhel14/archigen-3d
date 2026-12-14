import test from 'node:test';
import assert from 'node:assert/strict';
import { buildFacadeElevation, elevationWallFinishes } from '../src/geometry/facadeElevation.js';
import { createSampleHouse } from '../src/geometry/sampleHousePlan.js';

test('one registered side projects the real openings and slices one shared texture across storeys', () => {
  const layout = createSampleHouse();
  const upper = layout.storeys.find(level => level.id === 'upper');
  const roofWall = layout.walls.find(wall => wall.level_id === upper.id && wall.is_exterior);
  layout.storeys.push({ ...upper, id: 'annex', detached: true, elevation: 0 });
  layout.walls.push({ ...roofWall, id: 'annex_wall', level_id: 'annex' });

  const elevation = buildFacadeElevation(layout, 'ground_east');
  assert.equal(elevation.side, 'East');
  assert.equal(elevation.floorCount, 2);
  assert.equal(buildFacadeElevation(layout, 'annex_wall'), null);
  assert.ok(elevation.openings.some(opening => opening.type === 'door' && opening.sill_m < upper.elevation));
  assert.ok(elevation.openings.some(opening => opening.type === 'window' && opening.sill_m > upper.elevation));
  const ground = elevation.panels.find(panel => panel.wallId === 'ground_east');
  const above = elevation.panels.find(panel => panel.levelId === 'upper');
  assert.ok(above.y > ground.y);
  assert.notEqual(above.width, ground.width);
  const result = { uv_bounds: { u_min: .1, u_max: .9, v_min: .2, v_max: .8 }, texture_base64: 'atlas' };
  const finishes = elevationWallFinishes(result, elevation);
  assert.equal(finishes.has('annex_wall'), false);
  assert.equal(finishes.get(above.wallId).elevation, result);
  assert.ok(Math.abs(finishes.get(above.wallId).uv_bounds.v_min - finishes.get(ground.wallId).uv_bounds.v_max) < 1e-9);
  assert.ok(finishes.get(above.wallId).openings.every(opening => opening.sill_m < above.height));
});

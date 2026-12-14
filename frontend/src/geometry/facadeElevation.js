import { wallFacadeFrame } from './facadeGeometry.js';
import { buildingLevels, fitHouseOpenings } from './houseGeometry.js';

const sides = { East: [1, 0], West: [-1, 0], North: [0, -1], South: [0, 1] };
const dot = ([x, z], [a, b]) => x * a + z * b;
const buildingKey = level => level.building_id ?? (level.detached ? level.id : null);

export function facadeSide(frame) {
  const [x, z] = frame.outward;
  return Math.abs(x) >= Math.abs(z) ? (x >= 0 ? 'East' : 'West') : (z >= 0 ? 'South' : 'North');
}

export function facadeWallChoices(layout) {
  const levels = layout?.storeys || [];
  const choices = new Map();
  for (const wall of layout?.walls || []) {
    const frame = wall.is_exterior && wallFacadeFrame(wall);
    if (!frame) continue;
    const level = levels.find(item => item.id === wall.level_id);
    const family = level && levels.filter(item => buildingKey(item) === buildingKey(level));
    const grouped = family?.length > 1;
    const side = facadeSide(frame);
    const key = grouped ? JSON.stringify([buildingKey(level), side]) : wall.id;
    if (!choices.has(key)) choices.set(key, { side, level, grouped, walls: [] });
    choices.get(key).walls.push(wall);
  }
  return [...choices.values()];
}

export function buildFacadeElevation(layout, wallId) {
  const choice = facadeWallChoices(layout).find(item => item.walls.some(wall => wall.id === wallId));
  if (!choice?.grouped) return null;
  const outward = sides[choice.side];
  const direction = [outward[1], -outward[0]];
  const levels = buildingLevels(layout).filter(level => buildingKey(level) === buildingKey(choice.level));
  const byId = new Map(levels.map(level => [level.id, level]));
  const openingsByLevel = new Map(levels.map(level => [level.id, fitHouseOpenings(level, layout.metadata?.scale_meters_per_pixel)]));
  const members = choice.walls.map(wall => {
    const level = byId.get(wall.level_id);
    const frame = wallFacadeFrame(wall);
    const origin = frame.origin.map((n, axis) => n + level.offset[axis]);
    const projection = dot(frame.direction, direction);
    const openings = openingsByLevel.get(level.id).flatMap(opening => {
      if (opening.associated_wall !== wall.id || !opening.position_meters) return [];
      const delta = opening.position_meters.map((n, axis) => n - frame.origin[axis]);
      const along = dot(delta, frame.direction);
      if (Math.abs(dot(delta, frame.outward)) > .85 || along < 0 || along > frame.length_m) return [];
      const left = Math.max(0, along - opening.width_m / 2);
      const right = Math.min(frame.length_m, along + opening.width_m / 2);
      const height = Math.min(opening.height_m, level.height - opening.sill_m);
      if (height <= 0 || right <= left) return [];
      return [{ ...opening, position_along_wall_m: (left + right) / 2, width_m: right - left, height_m: height }];
    });
    return { wallId: wall.id, levelId: level.id, frame, projection, openings,
      x: dot(origin, direction), y: level.elevation, depth: dot(origin, outward),
      width: frame.length_m * projection, height: level.height };
  });
  const left = Math.min(...members.map(panel => panel.x));
  const bottom = Math.min(...members.map(panel => panel.y));
  const depth = Math.max(...members.map(panel => panel.depth));
  const width = Math.max(...members.map(panel => panel.x + panel.width)) - left;
  const height = Math.max(...members.map(panel => panel.y + panel.height)) - bottom;
  const frame = { origin: direction.map((n, axis) => n * left + outward[axis] * depth), direction, outward, length_m: width };
  const panels = members.map(panel => ({ ...panel, x: panel.x - left, y: panel.y - bottom }));
  const openings = panels.flatMap(panel => panel.openings.map((opening, index) => ({
    ...opening, id: `${panel.wallId}:${index}`, sill_m: panel.y + opening.sill_m,
    width_m: opening.width_m * panel.projection,
    position_along_wall_m: panel.x + opening.position_along_wall_m * panel.projection,
  })));
  return { side: choice.side, bottom, width, height, frame, panels, openings,
    floorCount: new Set(panels.map(panel => panel.levelId)).size };
}

export function elevationWallFinishes(result, elevation) {
  const { u_min, u_max, v_min, v_max } = result.uv_bounds;
  const u = x => u_min + (u_max - u_min) * x / elevation.width;
  const v = y => v_min + (v_max - v_min) * y / elevation.height;
  return new Map(elevation.panels.map(panel => [panel.wallId, {
    wall_id: panel.wallId, texture_base64: result.texture_base64, style: result.style, model: result.model,
    facade_frame: panel.frame, wall_height_m: panel.height, openings: panel.openings, elevation: result,
    uv_bounds: { u_min: u(panel.x), u_max: u(panel.x + panel.width),
      v_min: v(panel.y), v_max: v(panel.y + panel.height) },
  }]));
}

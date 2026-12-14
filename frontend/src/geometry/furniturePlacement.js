import ClipperLib from 'clipper-lib';
import { buildingLevels, combinePolygons, floorFootprints, signedDistanceToRing } from './houseGeometry.js';

const polygon = outer => ({ outer, holes: [] });
const ringArea = ring => Math.abs(ring.reduce((sum, p, i) => {
  const q = ring[(i + 1) % ring.length];
  return sum + p[0] * q[1] - q[0] * p[1];
}, 0)) / 2;
const area = polygons => polygons.reduce((sum, p) => sum + ringArea(p.outer) - (p.holes || []).reduce((s, h) => s + ringArea(h), 0), 0);
const intersectionArea = (a, b) => area(combinePolygons(a, b, ClipperLib.ClipType.ctIntersection));
const validPoint = p => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite);
const tolerance = .0001; // Same 1 cm² numerical overlap allowance as the room planner.

export function furnitureFootprint(item, position = item.position_m) {
  if (!validPoint(position) || !validPoint(item.position_m)) return [];
  if (item.footprint_polygon?.length >= 3 && item.footprint_polygon.every(validPoint)) {
    return item.footprint_polygon.map(([x, z]) => [x + position[0] - item.position_m[0], z + position[1] - item.position_m[1]]);
  }
  const [width, depth] = item.dimensions_m || [];
  if (![width, depth].every(v => Number.isFinite(v) && v > 0)) return [];
  const angle = (180 - (item.rotation_deg || 0)) * Math.PI / 180;
  const c = Math.cos(angle), s = Math.sin(angle);
  return [[-width/2, -depth/2], [width/2, -depth/2], [width/2, depth/2], [-width/2, depth/2]]
    .map(([x, z]) => [position[0] + x*c + z*s, position[1] - x*s + z*c]);
}

function doorZone(door, walls) {
  const p = door.position_meters || door.position;
  if (!validPoint(p)) return null;
  const wall = walls.find(w => w.id === door.associated_wall);
  const ring = wall?.polygon_meters || [];
  const edge = (wall?.axis_meters?.length===2 && wall.axis_meters.every(validPoint) ? wall.axis_meters : null) || ring.map((p, i) => [p, ring[(i+1)%ring.length]])
    .sort((a,b) => Math.hypot(b[1][0]-b[0][0],b[1][1]-b[0][1])-Math.hypot(a[1][0]-a[0][0],a[1][1]-a[0][1]))[0];
  // With no host direction, a conservative square keeps access clear.
  const dx = edge ? edge[1][0]-edge[0][0] : 1, dz = edge ? edge[1][1]-edge[0][1] : 0;
  const length = Math.hypot(dx, dz) || 1, u = [dx/length, dz/length], n = [-u[1],u[0]];
  const halfWidth = (door.width_m || .9)/2 + .06;
  const reach = Math.max(.65, Math.min(.85, door.width_m || .9));
  return polygon([[-halfWidth,-reach],[halfWidth,-reach],[halfWidth,reach],[-halfWidth,reach]]
    .map(([x,z]) => [p[0]+u[0]*x+n[0]*z,p[1]+u[1]*x+n[1]*z]));
}

// Precompute expensive polygon unions once at pointer-down, not on every frame.
export function createFurnitureMoveContext(layout, furnishings, roomId, itemId) {
  if (!layout) return null;
  const level = buildingLevels(layout).find(l => l.rooms?.some(r => r.id === roomId));
  const item = furnishings[roomId]?.items?.find(i => i.item_id === itemId);
  if (!level || !item || !furnitureFootprint(item).length) return null;
  const roomIds = new Set(level.rooms.map(room => room.id));
  const obstacles = item.category === 'rug' ? [] : Object.entries(furnishings).flatMap(([id, design]) =>
    !roomIds.has(id) || !design?.is_valid ? [] : (design.items || [])
      .filter(other => !(id === roomId && other.item_id === itemId) && other.category !== 'rug')
      .map(other => furnitureFootprint(other)).filter(ring => ring.length >= 3).map(polygon));
  return { level, item, roomId, itemId, floor: floorFootprints(level),
    walls: combinePolygons((level.walls || []).map(wall => wall.polygon_meters).filter(r => r?.length >= 3).map(polygon)),
    obstacles: combinePolygons(obstacles),
    doors: item.category === 'rug' ? [] : (level.doors || []).map(door => doorZone(door,level.walls || [])).filter(Boolean) };
}

export function checkFurniturePosition(context, position) {
  const fail = reason => ({ valid: false, reason });
  if (!context || !validPoint(position)) return fail('This piece cannot be moved.');
  const ring = furnitureFootprint(context.item, position), shape = [polygon(ring)];
  if (!ring.length || area(combinePolygons(shape,context.floor,ClipperLib.ClipType.ctDifference)) > tolerance) {
    return fail('Keep the whole piece on this floor.');
  }
  if (intersectionArea(shape,context.walls) > tolerance) return fail('Leave space for the wall.');
  if (intersectionArea(shape,context.obstacles) > tolerance) return fail('This spot overlaps another piece.');
  if (intersectionArea(shape,context.doors) > tolerance) return fail('Keep the doorway clear.');
  const rooms = context.level.rooms.filter(room => signedDistanceToRing(position,room.polygon_meters || []) >= -.001);
  if (!rooms.length) return fail('Place the piece inside a detected room.');
  rooms.sort((a,b) => intersectionArea(shape,[polygon(b.polygon_meters)])-intersectionArea(shape,[polygon(a.polygon_meters)]));
  return { valid: true, roomId: rooms[0].id, footprint: ring, reason: 'Release to place' };
}

export function applyFurnitureMove(layout, furnishings, move) {
  const context = createFurnitureMoveContext(layout,furnishings,move.roomId,move.itemId);
  const unchanged = { furnishings, valid: false };
  if (!context || (move.expectedItem && context.item !== move.expectedItem)) return unchanged;
  const position = move.position_m?.map(v => Math.round(v*1000)/1000);
  const checked = checkFurniturePosition(context,position);
  if (!checked.valid) return { ...unchanged, reason: checked.reason };
  if (position.every((v,i) => Math.abs(v-context.item.position_m[i]) < .0005)) return unchanged;
  const source = furnishings[move.roomId];
  const destination = furnishings[checked.roomId]?.is_valid ? furnishings[checked.roomId] : {
    room_id: checked.roomId, room_type: context.level.rooms.find(r => r.id === checked.roomId).room_type,
    preset: source.preset, seed: source.seed, is_valid: true, status: 'manual', failure_reason: null, items: [],
    metadata: { scale_m_per_px: layout.metadata?.scale_meters_per_pixel || source.metadata?.scale_m_per_px,
      scale_source: source.metadata?.scale_source, scale_uncalibrated: source.metadata?.scale_uncalibrated },
  };
  let itemId = move.itemId;
  if (checked.roomId !== move.roomId) {
    let suffix = 1;
    while (destination.items.some(i => i.item_id === itemId)) itemId = `${move.itemId}_moved_${suffix++}`;
  }
  const item = { ...context.item, item_id: itemId, position_m: position, footprint_polygon: checked.footprint,
    placement_rule: 'manual', wall_distance_cm: null, wall_contact_ratio: null };
  if (item.source !== 'custom') item.finish = item.finish || source.preset;
  const manual = (design, items) => ({ ...design, items, validation: null,
    metadata: { ...design.metadata, manual_placement: true } });
  const next = { ...furnishings };
  if (checked.roomId === move.roomId) next[move.roomId] = manual(source,source.items.map(i => i === context.item ? item : i));
  else {
    next[move.roomId] = manual(source,source.items.filter(i => i !== context.item));
    next[checked.roomId] = manual(destination,[...destination.items,item]);
  }
  return { furnishings: next, valid: true, roomId: checked.roomId, itemId };
}

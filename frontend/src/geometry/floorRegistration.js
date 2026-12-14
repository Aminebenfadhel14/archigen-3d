import ClipperLib from 'clipper-lib';
import { roofFootprints } from './roofGeometry.js';
import { combinePolygons, separateDrawingLevels, signedDistanceToRing } from './houseGeometry.js';
import { STOREY_HEIGHT_M } from './buildingDimensions.js';

const intersection = (a, b) => combinePolygons(a, b, ClipperLib.ClipType.ctIntersection);
const ringArea = ring => Math.abs(ring.reduce((sum, [x, z], i) => {
  const next = ring[(i + 1) % ring.length];
  return sum + x * next[1] - z * next[0];
}, 0)) / 2;
export const drawingArea = polygons => polygons.reduce((sum, p) => sum + ringArea(p.outer)
  - (p.holes || []).reduce((area, hole) => area + ringArea(hole), 0), 0);
export const floorLabel = number => number === 0 ? 'Ground floor' : number === 1 ? 'Upper floor' : `Floor ${number}`;
const anchorFor = polygons => polygons.flatMap(p => p.outer)
  .reduce((best, point) => !best || point[0] + point[1] < best[0] + best[1] ? point : best, null)?.slice();
const distanceTo = (point, polygons) => Math.min(...polygons.map(p => Math.max(0, -signedDistanceToRing(point, p.outer))));

export function detectDrawingPanels(layout) {
  const footprints = roofFootprints(layout);
  return footprints.sort((a, b) => Math.min(...a.outer.map(p => p[1])) - Math.min(...b.outer.map(p => p[1]))
    || Math.min(...a.outer.map(p => p[0])) - Math.min(...b.outer.map(p => p[0])))
    .map((polygon, index) => ({ id: `panel_${index}`, label: `Drawing ${index + 1}`,
      polygons: [polygon], anchor: anchorFor([polygon]), floor: null, floorVoids: [] }));
}

export function createFloorRegistrationDraft(layout) {
  if (layout.metadata?.floor_registration) return structuredClone(layout.metadata.floor_registration);
  const height = layout.walls?.[0]?.height_m || STOREY_HEIGHT_M;
  const floors = {};
  let panels;
  if (layout.storeys?.length) {
    const levels = [...layout.storeys].sort((a, b) => a.elevation - b.elevation);
    const origin = anchorFor(roofFootprints(levels[0]));
    panels = levels.map((level, index) => {
      floors[index] = { label: level.label, height: level.height };
      const polygons = roofFootprints(level);
      return { id: `panel_${index}`, label: `Drawing ${index + 1}`, polygons,
        anchor: origin.map((value, axis) => value - (level.offset?.[axis] || 0)),
        floor: level.detached ? null : index, floorVoids: level.floorVoids || [] };
    });
  } else panels = detectDrawingPanels(layout);
  for (let i = 0; i < panels.length; i++) floors[i] ||= { label: floorLabel(i), height };
  return { panels, floors };
}

export function makeDrawingRegion(layout, first, second, id) {
  const [x0, z0] = first.map((v, i) => Math.min(v, second[i]));
  const [x1, z1] = first.map((v, i) => Math.max(v, second[i]));
  if (x1 - x0 < .3 || z1 - z0 < .3) throw new Error('Draw a region at least 0.3 m wide and deep.');
  const polygons = intersection(roofFootprints(layout), [{ outer: [[x0, z0], [x1, z0], [x1, z1], [x0, z1]], holes: [] }]);
  if (!polygons.length) throw new Error('This region contains no detected building.');
  return { id, label: `Custom drawing ${id.replace('custom_', '')}`, polygons, anchor: anchorFor(polygons), floor: null, floorVoids: [] };
}

export function rescaleFloorRegistrationDraft(draft, ratio) {
  const point = values => values.map(value => value * ratio);
  return { ...structuredClone(draft), panels: draft.panels.map(panel => ({ ...panel,
    anchor: point(panel.anchor), polygons: panel.polygons.map(p => ({ outer: p.outer.map(point), holes: (p.holes || []).map(ring => ring.map(point)) })),
    floorVoids: (panel.floorVoids || []).map(ring => ring.map(point)),
  })) };
}

export function registerDrawingFloors(layout, draft) {
  const { panels, floors } = draft;
  const included = panels.filter(panel => panel.floor !== null);
  if (included.length < 2) throw new Error('Assign at least two drawings to different floors.');
  if (!included.some(panel => panel.floor === 0)) throw new Error('Choose a ground-floor drawing.');
  const numbers = included.map(panel => panel.floor);
  if (new Set(numbers).size !== numbers.length) throw new Error('Assign each floor to one drawing. Draw a larger region to combine split wings.');
  for (const panel of panels) {
    if (!panel.polygons.length || !panel.anchor?.every(Number.isFinite)) throw new Error('Every drawing needs an alignment point.');
    if (distanceTo(panel.anchor, panel.polygons) > .35) throw new Error(`The alignment point for ${panel.label} must be on its drawing.`);
    if (panel.floor !== null) {
      if (!Number.isInteger(panel.floor) || panel.floor < 0 || panel.floor > 50) throw new Error('Floor numbers must be whole numbers from 0 to 50.');
      const height = Number(floors[panel.floor]?.height);
      if (!Number.isFinite(height) || height < 1.8 || height > 12) throw new Error('Floor heights must be between 1.8 and 12 m.');
    }
  }
  for (let i = 0; i < panels.length; i++) {
    for (let j = i + 1; j < panels.length; j++) {
      if (drawingArea(intersection(panels[i].polygons, panels[j].polygons)) > .02) {
        throw new Error('Drawing regions overlap. Remove a duplicate region or redraw their boundaries.');
      }
    }
  }
  const ground = included.find(panel => panel.floor === 0);
  const defaultHeight = Number(floors[0].height);
  const levelId = panel => panel.floor === null ? `separate_${panel.id}` : `floor_${panel.floor}`;
  const assignedPanel = item => {
    const ring = item.polygon_meters;
    if (ring?.length >= 3) {
      const shape = [{ outer: ring, holes: [] }];
      const overlaps = panels.map(panel => drawingArea(intersection(shape, panel.polygons)));
      const largest = Math.max(...overlaps);
      // A region boundary must not cut a wall or room into two different floors.
      if (overlaps.filter(area => area > .02 && area > largest * .15).length > 1) {
        throw new Error('A drawing boundary crosses a detected wall or room. Adjust the region or repair that feature in the 2D editor.');
      }
      if (largest > .00001) return panels[overlaps.indexOf(largest)];
    }
    const point = item.position_meters || (ring?.length ? ring.reduce((sum, p) => sum.map((v, axis) => v + p[axis] / ring.length), [0, 0]) : null);
    if (!point) return null;
    const distances = panels.map(panel => distanceTo(point, panel.polygons));
    const best = Math.min(...distances);
    return best <= .35 ? panels[distances.indexOf(best)] : null;
  };
  const tag = item => {
    const panel = assignedPanel(item);
    return { ...item, level_id: panel ? levelId(panel) : 'unassigned' };
  };
  const walls = layout.walls.map(tag);
  const wallLevels = new Map(walls.map(wall => [wall.id, wall.level_id]));
  const tagOpening = opening => ({ ...opening, level_id: wallLevels.get(opening.associated_wall) || tag(opening).level_id });
  const rooms = layout.rooms.map(tag), doors = layout.doors.map(tagOpening), windows = layout.windows.map(tagOpening);
  const storeys = panels.map(panel => {
    const separate = panel.floor === null;
    const settings = separate ? null : floors[panel.floor];
    const elevation = separate ? 0 : Array.from({ length: panel.floor }, (_, index) => Number(floors[index]?.height || defaultHeight)).reduce((sum, n) => sum + n, 0);
    return { id: levelId(panel), panel_id: panel.id, label: separate ? `${panel.label} · separate` : ((settings.label || '').trim() || floorLabel(panel.floor)),
      building_id: separate ? `building_${panel.id}` : 'registered_house',
      elevation, height: separate ? defaultHeight : Number(settings.height), detached: separate,
      offset: separate ? [0, 0] : ground.anchor.map((value, axis) => value - panel.anchor[axis]),
      envelope: panel.polygons, floorVoids: panel.floorVoids || [] };
  }).sort((a, b) => a.elevation - b.elevation);
  const remainder = [...walls, ...rooms, ...doors, ...windows].filter(item => item.level_id === 'unassigned');
  if (remainder.length) storeys.push({ id: 'unassigned', label: 'Other detections · separate', detached: true,
    building_id: 'unassigned', elevation: 0, height: defaultHeight, offset: [0, 0],
    envelope: roofFootprints({ rooms: remainder.filter(item => item.polygon_meters) }), floorVoids: [] });
  return { ...layout, walls: walls.map(wall => ({ ...wall, openings: (wall.openings || []).map(tagOpening) })), rooms, doors, windows, storeys,
    metadata: { ...layout.metadata, floor_registration_review: false, level_alignment_source: 'user_registration',
      floor_registration: structuredClone(draft), unassigned_feature_count: remainder.length } };
}

export function clearFloorRegistration(layout) {
  return separateDrawingLevels(layout);
}

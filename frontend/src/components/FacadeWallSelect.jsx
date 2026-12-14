import React from 'react';
import { wallFacadeFrame } from '../geometry/facadeGeometry.js';
import { facadeWallChoices } from '../geometry/facadeElevation.js';

export default function FacadeWallSelect({ layout, value, onChange, disabled, showMap = false }) {
  const levels = layout?.storeys || [];
  const choices = facadeWallChoices(layout);
  const walls = choices.flatMap(choice => choice.walls);
  const combined = choices.some(choice => choice.grouped);
  const hasFinish = wall => Boolean(wall.facade_texture?.texture_base64);
  const selected = walls.find(wall => wall.id === value);
  const selectedChoice = choices.find(choice => choice.walls.includes(selected));
  const levelId = selected?.level_id ?? levels[0]?.id;
  const levelWalls = showMap ? layout?.walls.filter(wall => wall.level_id === levelId) || [] : [];
  const points = levelWalls.flatMap(wall => wall.polygon_meters || []);
  const bounds = points.reduce(([left, top, right, bottom], [x, z]) => [
    Math.min(left, x), Math.min(top, z), Math.max(right, x), Math.max(bottom, z),
  ], [Infinity, Infinity, -Infinity, -Infinity]);
  const [left, top, right, bottom] = bounds;
  const pad = Math.max(right - left, bottom - top) * .09;
  return (
    <div className="space-y-2">
      {showMap && points.length > 0 && (
        <div className="space-y-2">
          <svg aria-hidden="true" viewBox={[left - pad, top - pad, right - left + pad * 2, bottom - top + pad * 2].join(' ')}
            className="h-24 w-full rounded-lg border border-[#1d1d1f]/10 bg-[#f6f3eb] sm:h-28">
            {levelWalls.map(wall => (
              <polygon key={wall.id} points={wall.polygon_meters?.map(point => point.join(',')).join(' ')} fill="#dcd8d0" />
            ))}
            {walls.filter(wall => wall.level_id === levelId).map(wall => {
              const choice = choices.find(item => item.walls.includes(wall));
              const isSelected = choice === selectedChoice;
              const { origin, direction, length_m: length } = wallFacadeFrame(wall);
              const line = { x1: origin[0], y1: origin[1], x2: origin[0] + length * direction[0], y2: origin[1] + length * direction[1] };
              return (
                <g key={wall.id} data-wall-id={wall.id} onClick={disabled ? undefined : () => onChange(choice.walls[0].id)}
                  className={disabled ? undefined : 'cursor-pointer hover:opacity-70'}>
                  <title>{wall.id} · {hasFinish(wall) ? 'Finish applied' : 'Unfinished'}</title>
                  <line {...line} stroke="transparent" strokeWidth="12" vectorEffect="non-scaling-stroke" />
                  <line {...line} stroke={isSelected ? '#e64b15' : hasFinish(wall) ? '#267857' : '#68717a'}
                    strokeWidth={isSelected ? 5 : 3} strokeLinecap="round" vectorEffect="non-scaling-stroke" />
                </g>
              );
            })}
          </svg>
          <div className="flex flex-wrap justify-between gap-1 text-[10px] text-[#1d1d1f]/75">
            <span><span className="text-[#bc3e10]">●</span> Selected <span className="text-[#267857]">●</span> Applied</span>
            <span role="status">{walls.filter(hasFinish).length} of {walls.length} walls finished</span>
          </div>
        </div>
      )}
      <select
        aria-label={combined ? 'Exterior side' : 'Exterior wall'}
        className="w-full min-w-0 rounded-lg border border-[#1d1d1f]/20 bg-white px-2 py-2 text-xs"
        value={selectedChoice?.walls[0].id || ''}
        onChange={event => onChange(event.target.value)}
        disabled={disabled || !walls.length}
      >
        <option value="" disabled>{walls.length ? (combined ? 'Choose an exterior side' : 'Choose an exterior wall') : 'No exterior walls'}</option>
        {choices.map(({ walls, level, side, grouped }) => {
          const [wall] = walls;
          const finish = walls.every(hasFinish) ? `Applied · ${wall.facade_texture.style ?? 'Default facade'}` : 'Unfinished';
          const count = new Set(walls.map(item => item.level_id)).size;
          const name = wall.id.replace(/^(ground|upper)_/, '').replace(/_/g, ' ');
          return <option key={wall.id} value={wall.id}>
            {(grouped ? [side, `${count} ${count === 1 ? 'storey' : 'storeys'}`, finish]
              : [level?.label, side, name === side.toLowerCase() ? null : name, finish]).filter(Boolean).join(' · ')}
          </option>;
        })}
      </select>
    </div>
  );
}

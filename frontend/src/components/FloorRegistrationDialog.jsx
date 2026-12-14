import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Layers, X, Plus, Trash2, Move, Box } from 'lucide-react';
import Viewer3D from './Viewer3D.jsx';
import { buildingLevels, signedDistanceToRing } from '../geometry/houseGeometry.js';
import { createFloorRegistrationDraft, registerDrawingFloors, clearFloorRegistration,
  drawingArea, makeDrawingRegion, floorLabel } from '../geometry/floorRegistration.js';
import './floorRegistration.css';

const COLORS = ['#c24a26', '#297e97', '#8771ae', '#68854c', '#c18b32', '#a2547d'];
const polygonPath = polygons => polygons.map(p => [p.outer, ...(p.holes || [])]
  .map(ring => `M${ring.map(point => point.join(',')).join('L')}Z`).join('')).join('');

export default function FloorRegistrationDialog({ layout, imageUrl, onApply, onClose }) {
  const [draft, setDraft] = useState(() => createFloorRegistrationDraft(layout));
  const [selectedId, setSelectedId] = useState(draft.panels[0]?.id);
  const [tool, setTool] = useState('anchor');
  const [firstCorner, setFirstCorner] = useState(null);
  const [notice, setNotice] = useState('');
  const [previewMode, setPreviewMode] = useState('plan');
  const dialogRef = useRef(null);
  const nextId = useRef(Math.max(0, ...draft.panels.map(panel => Number(panel.id.match(/^custom_(\d+)$/)?.[1] ?? -1) + 1)));
  const scale = layout.metadata?.scale_meters_per_pixel || .03;
  const [width, height] = (layout.metadata?.canvas_size || [512, 512]).map(n => n * scale);
  const sourcePoints = layout.walls.flatMap(wall => wall.polygon_meters || []);
  const sourceBounds = sourcePoints.length ? [
    Math.min(...sourcePoints.map(p => p[0])), Math.min(...sourcePoints.map(p => p[1])),
    Math.max(...sourcePoints.map(p => p[0])), Math.max(...sourcePoints.map(p => p[1])),
  ] : [0, 0, width, height];
  const sourcePad = Math.max(sourceBounds[2] - sourceBounds[0], sourceBounds[3] - sourceBounds[1]) * .06;
  const included = draft.panels.filter(panel => panel.floor !== null);
  const compiled = useMemo(() => {
    try { return { layout: registerDrawingFloors(layout, draft), error: null }; }
    catch (error) { return { layout, error: error.message }; }
  }, [layout, draft]);
  const previewLevels = buildingLevels(compiled.layout);
  const previewPoints = previewLevels.flatMap(level => level.envelope?.flatMap(shape =>
    (Array.isArray(shape) ? shape : shape.outer).map(point => point.map((v, axis) => v + level.offset[axis]))) || []);
  const bounds = previewPoints.reduce(([a, b, c, d], [x, z]) => [Math.min(a, x), Math.min(b, z), Math.max(c, x), Math.max(d, z)], [0, 0, 1, 1]);
  const pad = Math.max(bounds[2] - bounds[0], bounds[3] - bounds[1]) * .08;
  const selected = draft.panels.find(panel => panel.id === selectedId);
  const levelColor = level => {
    const index = draft.panels.findIndex(panel => panel.id === level.panel_id);
    return index < 0 ? '#777f78' : COLORS[index % COLORS.length];
  };

  useEffect(() => {
    const previous = document.activeElement;
    const previousOverflow = document.body.style.getPropertyValue('overflow');
    const previousPriority = document.body.style.getPropertyPriority('overflow');
    document.body.style.setProperty('overflow', 'hidden', 'important');
    dialogRef.current?.querySelector('button')?.focus();
    const handleKey = event => {
      if (event.key === 'Escape') { event.preventDefault(); onClose(); }
      if (event.key !== 'Tab') return;
      const elements = [...dialogRef.current.querySelectorAll('button, input, select, [tabindex="0"]')]
        .filter(node => !node.disabled && node.getClientRects().length);
      const first = elements[0], last = elements.at(-1);
      if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last?.focus(); }
      else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first?.focus(); }
    };
    document.addEventListener('keydown', handleKey);
    return () => {
      document.body.style.setProperty('overflow', previousOverflow, previousPriority);
      document.removeEventListener('keydown', handleKey); previous?.focus();
    };
  }, [onClose]);

  const updatePanel = (id, changes) => setDraft(current => ({ ...current,
    panels: current.panels.map(panel => panel.id === id ? { ...panel, ...changes } : panel) }));
  const updateFloor = (number, changes) => setDraft(current => ({ ...current,
    floors: { ...current.floors, [number]: { ...current.floors[number], ...changes } } }));
  const mapPoint = event => {
    const svg = event.currentTarget.ownerSVGElement || event.currentTarget;
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse());
    return [point.x, point.y].map(value => Math.round(value * 1000) / 1000);
  };
  const pickPoint = (event, panel = selected) => {
    const point = mapPoint(event);
    if (tool === 'draw') {
      if (!firstCorner) { setFirstCorner(point); return; }
      try {
        const region = makeDrawingRegion(layout, firstCorner, point, `custom_${nextId.current++}`);
        setDraft(current => ({ ...current, panels: [...current.panels, region] }));
        setSelectedId(region.id); setTool('anchor'); setNotice('Assign the new drawing to a floor. Remove any overlapping old region.');
      } catch (error) { setNotice(error.message); }
      setFirstCorner(null);
    } else if (panel) {
      if (!panel.polygons.some(p => signedDistanceToRing(point, p.outer) >= -.35)) {
        setNotice('Choose a corner on the selected drawing.'); return;
      }
      setSelectedId(panel.id); updatePanel(panel.id, { anchor: point }); setNotice('Alignment point updated. Check the preview.');
    }
  };
  const assignFloor = (panel, value) => {
    const number = value === 'separate' ? null : Number(value);
    updatePanel(panel.id, { floor: number });
    if (number !== null && !draft.floors[number]) updateFloor(number, { label: floorLabel(number), height: draft.floors[0]?.height || 2.5 });
  };
  const useAll = () => setDraft(current => ({ ...current,
    panels: current.panels.map((panel, index) => ({ ...panel, floor: index })),
    floors: Object.fromEntries(current.panels.map((_, index) => [index,
      current.floors[index] || { label: floorLabel(index), height: current.floors[0]?.height || 2.5 }])),
  }));

  return <div className="floor-registration-backdrop">
    <section ref={dialogRef} role="dialog" aria-modal="true" aria-labelledby="floor-registration-title" className="floor-registration-dialog">
      <header className="registration-header">
        <div><span className="workspace-eyebrow">FLOORPLAN → MULTI-LEVEL HOUSE</span><h2 id="floor-registration-title">Arrange your floors</h2>
          <p>Assign drawings to floors, then choose the same physical corner on each drawing. Check the preview before applying.</p></div>
        <button onClick={onClose} aria-label="Close floor arrangement"><X size={20} /></button>
      </header>
      <div className="registration-body">
        <aside className="registration-settings">
          <div className="registration-actions"><button onClick={useAll} disabled={draft.panels.length < 2}><Layers size={14} />Use all drawings as floors</button>
            <button aria-pressed={tool === 'draw'} onClick={() => { setTool(tool === 'draw' ? 'anchor' : 'draw'); setFirstCorner(null); }}><Plus size={14} />Draw a region</button></div>
          <p className="field-help">Drawings must use the same scale and orientation. Keep detached buildings marked “Separate.” Draw a region if detection joined panels or split one floor into wings.</p>
          {draft.panels.map((panel, index) => <div key={panel.id} className={`registration-panel ${selectedId === panel.id ? 'is-selected' : ''}`} data-panel-id={panel.id}>
            <div className="registration-panel-title"><button onClick={() => { setSelectedId(panel.id); setTool('anchor'); }}>
              <i style={{ background: COLORS[index % COLORS.length] }} />{panel.label}<small>{drawingArea(panel.polygons).toFixed(1)} m²</small></button>
              <button aria-label={`Remove ${panel.label}`} onClick={() => { setDraft(current => ({ ...current, panels: current.panels.filter(p => p.id !== panel.id) })); if (selectedId === panel.id) setSelectedId(null); }}><Trash2 size={14} /></button></div>
            <label>Use drawing as<select aria-label={`Floor for ${panel.label}`} value={panel.floor ?? 'separate'} onChange={event => assignFloor(panel, event.target.value)}>
              <option value="separate">Separate building / drawing</option>
              {Array.from({ length: Math.min(51, Math.max(draft.panels.length, ...included.map(p => p.floor + 1), 2) + 1) }, (_, number) =>
                <option key={number} value={number} disabled={draft.panels.some(other => other.id !== panel.id && other.floor === number)}>{floorLabel(number)}</option>)}
            </select></label>
            {panel.floor !== null && <>
              <label>Floor name<input aria-label={`Name for ${panel.label}`} value={draft.floors[panel.floor]?.label || ''} onChange={event => updateFloor(panel.floor, { label: event.target.value })} /></label>
              <label>Wall height (m)<input aria-label={`Height for ${panel.label}`} type="number" min="1.8" max="12" step=".1" value={draft.floors[panel.floor]?.height ?? 2.5} onChange={event => updateFloor(panel.floor, { height: event.target.value })} /></label>
            </>}
            {selectedId === panel.id && <div className="registration-coordinates">
              {[0, 1].map(axis => <label key={axis}>Corner {axis ? 'Z' : 'X'} (m)<input aria-label={`Corner ${axis ? 'Z' : 'X'} for ${panel.label}`} type="number" step=".01" value={Number(panel.anchor[axis].toFixed(3))}
                onChange={event => updatePanel(panel.id, { anchor: panel.anchor.map((v, i) => i === axis ? Number(event.target.value) : v) })} /></label>)}
            </div>}
          </div>)}
          {!draft.panels.length && <p>No drawing regions. Use “Draw a region” to mark a floor.</p>}
        </aside>
        <main className="registration-workspace">
          <div className="registration-map-heading"><strong><Move size={15} />{tool === 'draw' ? 'Click two opposite corners of a drawing region' : 'Select a drawing, then click its matching corner'}</strong></div>
          <svg className="registration-source-map" aria-label="Floor drawing map" viewBox={`${sourceBounds[0] - sourcePad} ${sourceBounds[1] - sourcePad} ${sourceBounds[2] - sourceBounds[0] + 2 * sourcePad} ${sourceBounds[3] - sourceBounds[1] + 2 * sourcePad}`} onClick={event => pickPoint(event)}>
            {imageUrl && <image href={imageUrl} x="0" y="0" width={width} height={height} preserveAspectRatio="xMidYMid meet" opacity=".45" />}
            {draft.panels.map((panel, index) => <g key={panel.id} data-drawing={panel.id} onClick={event => { if (tool === 'anchor') { event.stopPropagation(); if (selectedId !== panel.id) setSelectedId(panel.id); else pickPoint(event, panel); } }}>
              <path d={polygonPath(panel.polygons)} fill={COLORS[index % COLORS.length]} fillOpacity=".12" fillRule="evenodd" stroke={COLORS[index % COLORS.length]} strokeWidth={selectedId === panel.id ? 3 : 1.5} vectorEffect="non-scaling-stroke" />
              <circle cx={panel.anchor[0]} cy={panel.anchor[1]} r={Math.max(width, height) * .009} fill={COLORS[index % COLORS.length]} stroke="white" strokeWidth="2" vectorEffect="non-scaling-stroke" />
              <text x={panel.anchor[0]} y={panel.anchor[1] - height * .018} fontSize={height * .025} fill="#1d1d1f">{index + 1}</text>
            </g>)}
            {firstCorner && <circle cx={firstCorner[0]} cy={firstCorner[1]} r={width * .008} fill="#f0500f" />}
          </svg>
          <div className="registration-preview-heading"><h3>Arrangement preview</h3><div>
            <button aria-pressed={previewMode === 'plan'} onClick={() => setPreviewMode('plan')}><Layers size={14} />Plan overlay</button>
            <button aria-pressed={previewMode === '3d'} onClick={() => setPreviewMode('3d')}><Box size={14} />3D preview</button></div></div>
          <div className="registration-preview">
            {previewMode === '3d' ? <Viewer3D layout={compiled.layout} numFloors={1} isSplit /> : <svg aria-label="Aligned floor preview" viewBox={`${bounds[0] - pad} ${bounds[1] - pad} ${bounds[2] - bounds[0] + pad * 2} ${bounds[3] - bounds[1] + pad * 2}`}>
              {previewLevels.map(level => <g key={level.id} transform={`translate(${level.offset.join(',')})`}>
                <path d={polygonPath(level.envelope.map(p => Array.isArray(p) ? { outer: p, holes: [] } : p))} fill={levelColor(level)} fillOpacity=".08" fillRule="evenodd" stroke={levelColor(level)} strokeWidth="2" vectorEffect="non-scaling-stroke" />
              </g>)}
            </svg>}
          </div>
          {!compiled.error && <div className="registration-level-legend">{previewLevels.map(level => <span key={level.id}><i style={{ background: levelColor(level) }} />{level.label} · {level.elevation.toFixed(2)} m</span>)}</div>}
          <p role="status" className={compiled.error && included.length ? 'registration-error' : 'field-help'}>{compiled.error || (compiled.layout.metadata?.unassigned_feature_count ? `${compiled.layout.metadata.unassigned_feature_count} detections outside the regions will stay separate.` : 'Preview ready. The original 2D drawing and room classifications are preserved.')}</p>
          {notice && <p className="field-help">{notice}</p>}
        </main>
      </div>
      <footer className="registration-footer"><button className="secondary-action" onClick={() => onApply(clearFloorRegistration(layout))}>Keep all drawings separate</button>
        <div><button className="secondary-action" onClick={onClose}>Cancel</button><button className="primary-action" disabled={Boolean(compiled.error)} onClick={() => onApply(compiled.layout)}>Apply floor arrangement</button></div></footer>
    </section>
  </div>;
}

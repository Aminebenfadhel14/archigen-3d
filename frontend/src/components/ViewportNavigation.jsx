import React, { useCallback, useEffect, useRef, useState } from 'react';
import { ChevronDown, ChevronUp, Maximize2, Move, RotateCcw, RotateCw } from 'lucide-react';
import './viewportNavigation.css';

// A shared, time-based hold control for mouse, pen, touch and keyboard users.
export default function ViewportNavigation({ label, onRotate, onTilt, onReset }) {
  const callbacks = useRef({ onRotate, onTilt });
  callbacks.current = { onRotate, onTilt };
  const hold = useRef(null);
  const frame = useRef(null);
  const [active, setActive] = useState(null);

  const step = useCallback((action, seconds) => {
    const angle = seconds * Math.PI / 3; // 60 degrees per second, independent of FPS.
    if (action === 'left' || action === 'right') callbacks.current.onRotate(action === 'left' ? -angle : angle);
    else callbacks.current.onTilt?.(action === 'up' ? -angle : angle);
  }, []);

  const stop = useCallback(() => {
    const previous = hold.current;
    hold.current = null;
    if (frame.current !== null) cancelAnimationFrame(frame.current);
    frame.current = null;
    setActive(null);
    if (previous?.element.hasPointerCapture?.(previous.pointerId)) {
      previous.element.releasePointerCapture(previous.pointerId);
    }
  }, []);

  const start = (action, event, key = null) => {
    event.preventDefault();
    event.stopPropagation();
    if (hold.current) return;
    const element = event.currentTarget;
    if (key === null) element.setPointerCapture(event.pointerId);
    hold.current = { action, element, pointerId: event.pointerId, key, last: performance.now() };
    setActive(action);
    step(action, .06); // A short click still produces a visible adjustment.
    const tick = now => {
      const current = hold.current;
      if (!current) return;
      step(current.action, Math.min(.05, (now - current.last) / 1000));
      current.last = now;
      frame.current = requestAnimationFrame(tick);
    };
    frame.current = requestAnimationFrame(tick);
  };

  useEffect(() => {
    const release = event => {
      const current = hold.current;
      if (current && (event.type === 'keyup' ? event.key === current.key : event.pointerId === current.pointerId)) stop();
    };
    const hide = () => { if (document.hidden) stop(); };
    window.addEventListener('pointerup', release);
    window.addEventListener('pointercancel', release);
    window.addEventListener('keyup', release);
    window.addEventListener('blur', stop);
    document.addEventListener('visibilitychange', hide);
    return () => {
      window.removeEventListener('pointerup', release);
      window.removeEventListener('pointercancel', release);
      window.removeEventListener('keyup', release);
      window.removeEventListener('blur', stop);
      document.removeEventListener('visibilitychange', hide);
      hold.current = null;
      if (frame.current !== null) cancelAnimationFrame(frame.current);
    };
  }, [stop]);

  const buttons = [['left', RotateCcw, 'Rotate left'], ['right', RotateCw, 'Rotate right'],
    ...(onTilt ? [['up', ChevronUp, 'Tilt up'], ['down', ChevronDown, 'Tilt down']] : [])];

  return (
    <div className="viewport-navigation" data-viewport-ui role="group" aria-label={`${label} navigation`}>
      <span className="viewport-navigation-hint"><Move size={12} aria-hidden="true" />Drag to move</span>
      <div className="viewport-navigation-buttons">
        {buttons.map(([action, Icon, name]) => <button key={action} type="button"
          aria-label={`${name} — ${label}`} aria-pressed={active === action}
          title={`${name} (hold to continue)`}
          onPointerDown={event => { if (event.button === 0) start(action, event); }}
          onPointerUp={stop} onPointerCancel={stop} onLostPointerCapture={stop}
          onKeyDown={event => {
            if (event.key === ' ' || event.key === 'Enter') {
              event.preventDefault();
              if (!event.repeat) start(action, event, event.key);
            }
          }}
          onKeyUp={event => { if (event.key === ' ' || event.key === 'Enter') stop(); }}
          onBlur={stop}
          onClick={event => {
            // Screen-reader activation may dispatch click without pointer/key events.
            if (event.detail === 0) step(action, .25);
          }}
        ><Icon size={17} aria-hidden="true" /></button>)}
        <button type="button" aria-label={`Reset view — ${label}`} title="Reset view"
          onClick={() => { stop(); onReset(); }}><Maximize2 size={16} aria-hidden="true" /></button>
      </div>
      <span className="viewport-navigation-caption">Hold arrows to rotate · Scroll to zoom</span>
    </div>
  );
}

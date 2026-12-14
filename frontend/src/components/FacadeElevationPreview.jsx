import React, { useId } from 'react';

export default function FacadeElevationPreview({ elevation, texture, bounds }) {
  const clipId = useId();
  const { side, floorCount, width, height, panels, openings } = elevation;
  const panelRects = panels.map(panel => <rect key={panel.wallId} x={panel.x}
    y={height - panel.y - panel.height} width={panel.width} height={panel.height} />);
  const imageWidth = texture ? width / (bounds.u_max - bounds.u_min) : 0;
  const imageHeight = texture ? height / (bounds.v_max - bounds.v_min) : 0;
  return (
    <svg role="img" aria-label={`${side} ${texture ? 'texture' : 'elevation'} across ${floorCount} ${floorCount === 1 ? 'storey' : 'storeys'}`}
      data-testid={texture ? 'facade-elevation-texture' : 'facade-elevation-preview'}
      viewBox={`0 0 ${width} ${height}`} className="h-64 w-full max-w-full">
      {texture ? <>
        <defs><clipPath id={clipId}>{panelRects}</clipPath></defs>
        <image href={texture} x={-bounds.u_min * imageWidth} y={-(1 - bounds.v_max) * imageHeight}
          width={imageWidth} height={imageHeight} preserveAspectRatio="none" clipPath={`url(#${clipId})`} />
      </> : <>
        <g fill="#0030ff">{panelRects}</g>
        {openings.map(opening => <rect key={opening.id}
          x={opening.position_along_wall_m - opening.width_m / 2} y={height - opening.sill_m - opening.height_m}
          width={opening.width_m} height={opening.height_m} fill={opening.type === 'door' ? '#00cfff' : '#0080ff'} />)}
      </>}
    </svg>
  );
}

import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AUTOPLAY_PLANES, DEFAULT_DRAG_PLANES, SPHERE_IMAGE_RADIUS, convexHull, createViewController, facetRidges,
  normalizeVertices, planesFor, projectPoint, resetViewController, rotateInPlane,
} from './polytopeView.js';
import './polytope-canvas.css';

/**
 * One canvas for 3D, 4D and 5D polytopes (see polytopeView.js for the projection).
 *
 * vertices    lattice coordinates (any dimension 3–5), never modified
 * edges       [[i, j], …] – only certified/stored edges are drawn
 * facets      [[i, j, k, …], …] vertex indices of each facet (optional)
 * controller  shared view state for linked viewers (createViewController)
 * playing     slow automatic rotation
 * showVectors rays from the origin to every vertex (in the dual: primal facet normals)
 */
const SENSITIVITY = 0.008;
const MAX_PITCH = Math.PI / 2 - 0.02;
const COLORS = {
  cyan: { edge: [112, 220, 246], fill: [96, 214, 236], vertex: '#dbfbff' },
  violet: { edge: [181, 146, 255], fill: [168, 140, 255], vertex: '#eee4ff' },
};
const ACCENT = { edge: [252, 191, 104], fill: [252, 191, 104], vertex: '#ffe9c7' };
const LIGHT = (() => { const l = [-0.45, 0.6, 0.66]; const n = Math.hypot(...l); return l.map(x => x / n); })();
const rgba = (c, a) => `rgba(${c[0]},${c[1]},${c[2]},${a.toFixed(3)})`;
const mix = (c, t) => c.map(x => Math.round(x + (255 - x) * t));
const FACET_NAMES = { 3: 'polygon', 4: '3D cell', 5: '4D facet' };

function polygonPath(ctx, points) {
  ctx.beginPath();
  points.forEach((p, i) => (i ? ctx.lineTo(p.sx, p.sy) : ctx.moveTo(p.sx, p.sy)));
  ctx.closePath();
}

/** Outward unit normal of a planar polygon in view space, or null if degenerate. */
function planeNormal(points, inside) {
  const [a] = points;
  for (let i = 1; i < points.length - 1; i += 1) {
    const u = points[i].space.map((x, k) => x - a.space[k]);
    for (let j = i + 1; j < points.length; j += 1) {
      const v = points[j].space.map((x, k) => x - a.space[k]);
      const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
      const len = Math.hypot(...n);
      if (len > 1e-9) {
        const centre = [0, 1, 2].map(k => points.reduce((s, p) => s + p.space[k], 0) / points.length);
        const sign = Math.sign(n.reduce((s, x, k) => s + x * (centre[k] - inside[k]), 0)) || 1;
        return n.map(x => (sign * x) / len);
      }
    }
  }
  return null;
}

/** Glass-like fill of a planar polygon: lit front, faint back. */
function fillLit(ctx, polygon, inside, color, strength) {
  const n = planeNormal(polygon, inside);
  const hull = convexHull(polygon.map(p => ({ ...p, x: p.sx, y: p.sy })));
  if (hull.length < 3) return;
  polygonPath(ctx, hull);
  if (!n || n[2] <= 0) { ctx.fillStyle = rgba(color, 0.045 * strength); ctx.fill(); return; }
  const light = Math.max(0, n.reduce((s, x, k) => s + x * LIGHT[k], 0));
  ctx.fillStyle = rgba(mix(color, 0.35 * light), (0.08 + 0.17 * light) * strength);
  ctx.fill();
}

export default function PolytopeCanvas({
  vertices = [], edges = [], facets = [], center = 'sphere', tint = 'cyan', controller = null,
  playing = false, showEdges = true, showVectors = false, className = '', label = 'Polytope projection',
}) {
  const dimension = vertices[0]?.length ?? 3;
  const canvasRef = useRef(null);
  const ownController = useRef(null);
  if (!ownController.current || ownController.current.dimension !== dimension) ownController.current = createViewController(dimension);
  const view = controller ?? ownController.current;

  const [mode, setMode] = useState('orbit');
  const [planeIds, setPlaneIds] = useState(() => DEFAULT_DRAG_PLANES[dimension] ?? ['0-2', '1-2']);
  const [facetMode, setFacetMode] = useState('translucent');
  const [facetIndex, setFacetIndex] = useState(0);
  const planes = useMemo(() => planesFor(dimension), [dimension]);

  const geometry = useMemo(() => {
    const { points, origin } = normalizeVertices(vertices, center);
    const valid = (facets ?? []).filter(f => Array.isArray(f) && f.length >= dimension && f.every(i => i >= 0 && i < points.length));
    return { points, origin, facets: valid, edges: (edges ?? []).filter(([a, b]) => points[a] && points[b]) };
  }, [vertices, edges, facets, center, dimension]);
  const facetCount = geometry.facets.length;
  const current = facetCount ? Math.min(facetIndex, facetCount - 1) : 0;
  const spotlight = useMemo(() => {
    if (facetMode !== 'single' || !facetCount) return null;
    const members = new Set(geometry.facets[current]);
    return {
      members,
      ridges: dimension >= 4 ? facetRidges(geometry.facets, current, dimension - 1) : [],
      edges: geometry.edges.filter(([a, b]) => members.has(a) && members.has(b)),
    };
  }, [facetMode, facetCount, geometry, current, dimension]);

  // Everything the render loop reads lives in a ref, so the loop never restarts on prop changes.
  const live = useRef({});
  live.current = { view, geometry, spotlight, facetMode, tint, showEdges, showVectors, playing, dimension };
  const dirty = useRef(true);
  const drag = useRef(null);
  useEffect(() => { dirty.current = true; }, [view, geometry, spotlight, facetMode, tint, showEdges, showVectors]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    let frame = 0; let width = 1; let height = 1; let previous = 0; let visible = true;
    let lastVersion = -1; let lastView = null;

    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      width = Math.max(rect.width, 1); height = Math.max(rect.height, 1);
      canvas.width = Math.round(width * ratio); canvas.height = Math.round(height * ratio);
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      dirty.current = true;
    };

    const draw = () => {
      const s = live.current;
      const { points, origin, facets: allFacets, edges: allEdges } = s.geometry;
      const colors = COLORS[s.tint] ?? COLORS.cyan;
      ctx.clearRect(0, 0, width, height);
      const radius = Math.max(10, Math.min(width, height) / 2 - 8);
      const cx = width / 2; const cy = height / 2;
      const scale = radius / SPHERE_IMAGE_RADIUS;

      // Reference circle: outline of the smallest sphere enclosing the polytope (see polytopeView.js).
      ctx.beginPath(); ctx.arc(cx, cy, radius, 0, Math.PI * 2);
      ctx.strokeStyle = rgba(colors.edge, 0.14); ctx.lineWidth = 0.8; ctx.stroke();
      if (!points.length) return;

      const projected = points.map(p => {
        const q = projectPoint(p, s.view.orientation, s.view.orbit);
        return { ...q, sx: cx + q.x * scale, sy: cy - q.y * scale, t: (q.depth + 1) / 2 };
      });
      const inside = [0, 1, 2].map(k => projected.reduce((sum, p) => sum + p.space[k], 0) / projected.length);
      const facetPoints = f => f.map(i => projected[i]);
      const meanDepth = list => list.reduce((sum, p) => sum + p.depth, 0) / list.length;

      // Facets, back to front. 3D: lit translucent faces. 4D/5D: each bounding facet as a faint
      // volume (its projection is the convex hull of its projected vertices).
      if (s.facetMode === 'translucent' && allFacets.length) {
        const list = allFacets.map(f => facetPoints(f)).sort((a, b) => meanDepth(a) - meanDepth(b));
        const strength = s.dimension === 3 ? 1 : Math.min(0.13, Math.max(0.04, 1 / allFacets.length));
        for (const polygon of list) {
          if (s.dimension === 3) { fillLit(ctx, polygon, inside, colors.fill, 1); continue; }
          const hull = convexHull(polygon.map(p => ({ ...p, x: p.sx, y: p.sy })));
          if (hull.length < 3) continue;
          polygonPath(ctx, hull);
          ctx.fillStyle = rgba(mix(colors.fill, 0.15), strength * (0.55 + 0.45 * (meanDepth(polygon) + 1) / 2));
          ctx.fill();
        }
      }

      const sp = s.facetMode === 'single' ? s.spotlight : null;
      if (s.showVectors) {
        const o = projectPoint(origin, s.view.orientation, s.view.orbit);
        ctx.strokeStyle = 'rgba(252,191,104,.5)'; ctx.lineWidth = 1;
        for (const p of projected) { ctx.beginPath(); ctx.moveTo(cx + o.x * scale, cy - o.y * scale); ctx.lineTo(p.sx, p.sy); ctx.stroke(); }
      }
      if (s.showEdges) {
        const sorted = allEdges.map(([a, b]) => ({ a: projected[a], b: projected[b], t: (projected[a].t + projected[b].t) / 2 }))
          .sort((e, f) => e.t - f.t);
        for (const e of sorted) {
          ctx.strokeStyle = rgba(colors.edge, (0.2 + 0.58 * e.t) * (sp ? 0.42 : 1));
          ctx.lineWidth = 0.85 + 0.65 * e.t;
          ctx.beginPath(); ctx.moveTo(e.a.sx, e.a.sy); ctx.lineTo(e.b.sx, e.b.sy); ctx.stroke();
        }
      }

      // One facet at a time: the facet as a translucent solid in the accent colour.
      if (sp) {
        const own = facetPoints([...sp.members]);
        if (s.dimension === 3) fillLit(ctx, own, inside, ACCENT.fill, 2.2);
        else {
          const hull = convexHull(own.map(p => ({ ...p, x: p.sx, y: p.sy })));
          if (hull.length >= 3) { polygonPath(ctx, hull); ctx.fillStyle = rgba(ACCENT.fill, 0.07); ctx.fill(); }
          const ridges = sp.ridges.map(r => facetPoints(r)).sort((a, b) => meanDepth(a) - meanDepth(b));
          const ownCentre = [0, 1, 2].map(k => own.reduce((sum, p) => sum + p.space[k], 0) / own.length);
          for (const ridge of ridges) {
            if (s.dimension === 4) fillLit(ctx, ridge, ownCentre, ACCENT.fill, 1.5);
            else {
              const rh = convexHull(ridge.map(p => ({ ...p, x: p.sx, y: p.sy })));
              if (rh.length < 3) continue;
              polygonPath(ctx, rh); ctx.fillStyle = rgba(ACCENT.fill, 0.05 + 0.06 * (meanDepth(ridge) + 1) / 2); ctx.fill();
            }
          }
        }
        if (s.showEdges) {
          for (const [a, b] of sp.edges) {
            const t = (projected[a].t + projected[b].t) / 2;
            ctx.strokeStyle = rgba(ACCENT.edge, 0.55 + 0.4 * t); ctx.lineWidth = 1.3 + 0.7 * t;
            ctx.beginPath(); ctx.moveTo(projected[a].sx, projected[a].sy); ctx.lineTo(projected[b].sx, projected[b].sy); ctx.stroke();
          }
        }
      }

      const base = points.length <= 12 ? 3 : points.length <= 40 ? 2.4 : 1.9;
      projected.map((p, i) => ({ p, i })).sort((a, b) => a.p.t - b.p.t).forEach(({ p, i }) => {
        const marked = sp?.members.has(i);
        ctx.fillStyle = marked ? ACCENT.vertex : colors.vertex;
        ctx.globalAlpha = sp && !marked ? 0.55 : 1;
        ctx.beginPath(); ctx.arc(p.sx, p.sy, base * (0.7 + 0.5 * p.t) * (marked ? 1.15 : 1), 0, Math.PI * 2); ctx.fill();
      });
      ctx.globalAlpha = 1;
    };

    const loop = timestamp => {
      const s = live.current;
      const delta = previous ? Math.min((timestamp - previous) / 1000, 0.1) : 0;
      previous = timestamp;
      if (s.playing && !drag.current && !reducedMotion && visible && delta) {
        if (s.dimension === 3) s.view.orbit.yaw += 0.22 * delta;
        for (const [a, b, speed] of AUTOPLAY_PLANES[s.dimension] ?? []) rotateInPlane(s.view.orientation, a, b, speed * delta);
        s.view.version += 1;
      }
      if (dirty.current || s.view !== lastView || s.view.version !== lastVersion) {
        dirty.current = false; lastView = s.view; lastVersion = s.view.version;
        draw();
      }
      frame = window.requestAnimationFrame(loop);
    };

    resize();
    const resizeObserver = new ResizeObserver(resize);
    resizeObserver.observe(canvas);
    const visibility = typeof IntersectionObserver === 'undefined' ? null
      : new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; });
    visibility?.observe(canvas);
    frame = window.requestAnimationFrame(loop);
    return () => { window.cancelAnimationFrame(frame); resizeObserver.disconnect(); visibility?.disconnect(); };
  }, []);

  function rotate(dx, dy) {
    if (mode === 'orbit') {
      view.orbit.yaw += dx * SENSITIVITY;
      view.orbit.pitch = Math.max(-MAX_PITCH, Math.min(MAX_PITCH, view.orbit.pitch + dy * SENSITIVITY));
    } else {
      const [h, v] = planeIds.map(id => planes.find(p => p.id === id));
      if (dx && h) rotateInPlane(view.orientation, h.a, h.b, dx * SENSITIVITY);
      if (dy && v) rotateInPlane(view.orientation, v.a, v.b, dy * SENSITIVITY);
    }
    view.version += 1;
  }
  const step = by => setFacetIndex(i => (facetCount ? (Math.min(i, facetCount - 1) + by + facetCount) % facetCount : 0));
  const facetName = FACET_NAMES[dimension] ?? 'facet';

  return (
    <div className={`pv ${className}`}>
      <div className="pv-tools">
        {dimension > 3 && <div className="pv-segment" role="group" aria-label="Rotation mode">
          <button type="button" className={mode === 'orbit' ? 'is-active' : ''} aria-pressed={mode === 'orbit'} onClick={() => setMode('orbit')}>3D view</button>
          <button type="button" className={mode === 'nd' ? 'is-active' : ''} aria-pressed={mode === 'nd'} onClick={() => setMode('nd')}>True {dimension}D</button>
        </div>}
        {dimension > 3 && mode === 'nd' && planeIds.map((id, k) => (
          <label className="pv-plane" key={k}>{k === 0 ? '↔' : '↕'}
            <select value={id} aria-label={`${k === 0 ? 'Horizontal' : 'Vertical'} rotation plane`}
              onChange={e => setPlaneIds(old => old.map((x, j) => (j === k ? e.target.value : x)))}>
              {planes.map(p => <option key={p.id} value={p.id}>{p.label}</option>)}
            </select>
          </label>
        ))}
        <div className="pv-tools-end">
          {facetCount > 0 && <select className="pv-facets" value={facetMode} aria-label="Facet display" onChange={e => setFacetMode(e.target.value)}>
            <option value="off">Facets: off</option>
            <option value="translucent">Facets: translucent</option>
            <option value="single">Facets: one by one</option>
          </select>}
          {facetMode === 'single' && facetCount > 0 && <span className="pv-stepper">
            <button type="button" aria-label="Previous facet" onClick={() => step(-1)}>‹</button>
            <span aria-live="polite">{current + 1}/{facetCount}</span>
            <button type="button" aria-label="Next facet" onClick={() => step(1)}>›</button>
          </span>}
          <button type="button" onClick={() => resetViewController(view)} title="Reset the camera and the orientation">Reset</button>
        </div>
      </div>
      <canvas
        ref={canvasRef} className="pv-canvas" tabIndex={0} role="img"
        aria-label={`${label}. Drag or use the arrow keys to rotate${mode === 'nd' ? ` in the planes ${planeIds.join(' and ')}` : ''}.`}
        onPointerDown={e => {
          if (e.button !== 0 || drag.current) return;
          e.preventDefault();
          drag.current = { id: e.pointerId, x: e.clientX, y: e.clientY };
          e.currentTarget.setPointerCapture(e.pointerId);
        }}
        onPointerMove={e => {
          const d = drag.current;
          if (!d || d.id !== e.pointerId) return;
          rotate(e.clientX - d.x, e.clientY - d.y);
          d.x = e.clientX; d.y = e.clientY;
        }}
        onPointerUp={e => { if (drag.current?.id === e.pointerId) drag.current = null; }}
        onPointerCancel={() => { drag.current = null; }}
        onLostPointerCapture={() => { drag.current = null; }}
        onKeyDown={e => {
          const move = { ArrowLeft: [-12, 0], ArrowRight: [12, 0], ArrowUp: [0, -12], ArrowDown: [0, 12] }[e.key];
          if (move) { e.preventDefault(); rotate(...move); }
          if (facetMode === 'single' && (e.key === '[' || e.key === ']')) { e.preventDefault(); step(e.key === ']' ? 1 : -1); }
        }}
      />
      {facetMode === 'single' && facetCount > 0 && <p className="pv-facet-info">
        Facet {current + 1} of {facetCount} · {facetName} with {geometry.facets[current].length} vertices
      </p>}
    </div>
  );
}

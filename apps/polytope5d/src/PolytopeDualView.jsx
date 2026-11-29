import { useRef, useState } from 'react';
import PolytopeCanvas from './PolytopeCanvas.jsx';
import { copyViewController, createViewController } from './polytopeView.js';
import './dualview.css';

/**
 * A polytope Δ and its polar dual Δ* side by side (3D, 4D and 5D pages).
 * primal / dual: { vertices, edges, facets }; dual may be null (then Δ is shown alone).
 */
export default function PolytopeDualView({
  dimension, primal, dual = null, kicker, intro, status = null, footnote = null,
  edgesToggle = false, className = '',
}) {
  const [linked, setLinked] = useState(true);
  const [swapped, setSwapped] = useState(false);
  const [showNormals, setShowNormals] = useState(false);
  const [showEdges, setShowEdges] = useState(true);
  const controllers = useRef(null);
  if (!controllers.current || controllers.current.shared.dimension !== dimension) {
    controllers.current = { shared: createViewController(dimension), left: createViewController(dimension), right: createViewController(dimension) };
  }
  const c = controllers.current;

  const changeLink = next => {
    if (next) c.shared = copyViewController(c.left);
    else { c.left = copyViewController(c.shared); c.right = copyViewController(c.shared); }
    setLinked(next);
  };

  const panels = [
    { key: 'primal', name: 'Δ', caption: 'Original polytope · integer lattice vertices', tint: 'cyan', ...primal },
    ...(dual ? [{ key: 'dual', name: 'Δ*', caption: 'Polar dual · its vertices are the primitive facet normals of Δ', tint: 'violet', ...dual }] : []),
  ];
  if (swapped && dual) panels.reverse();

  return (
    <section className={`dualview ${className}`} aria-label={`${dimension}D polytope${dual ? ' and its polar dual' : ''}`}>
      <div className="dualview-header">
        <div>
          <div className="dualview-kicker">{kicker ?? `EXACT ${dimension}D POLAR DUALITY`}</div>
          <h3>{dual ? 'One polytope. Two perspectives.' : 'The polytope'}</h3>
          <p>{intro ?? `Exact ${dimension}D coordinates projected to 2D. Drag to rotate; facets can be shown translucent or one at a time.`}</p>
        </div>
        <div className="dualview-toolbar">
          {dual && <label className="dualview-toggle"><input type="checkbox" checked={linked} onChange={e => changeLink(e.target.checked)} />Link rotation</label>}
          {edgesToggle && <label className="dualview-toggle"><input type="checkbox" checked={showEdges} onChange={e => setShowEdges(e.target.checked)} />Edges</label>}
          {dual && <label className="dualview-toggle"><input type="checkbox" checked={showNormals} onChange={e => setShowNormals(e.target.checked)} />Normals</label>}
          {dual && <button type="button" onClick={() => setSwapped(v => !v)}>Swap</button>}
        </div>
      </div>
      <div className={`dualview-grid${dual ? '' : ' dualview-solo'}`}>
        {panels.map((p, i) => (
          <div className="dualview-panel" key={p.key}>
            <div className="dualview-panel-heading">
              <strong>{p.name}</strong>
              <span>{p.vertices?.length ?? 0} vertices · {p.edges?.length ?? 0} edges{p.facets?.length ? ` · ${p.facets.length} facets` : ''}</span>
            </div>
            <PolytopeCanvas
              vertices={p.vertices} edges={p.edges} facets={p.facets} tint={p.tint}
              controller={linked ? c.shared : (i === 0 ? c.left : c.right)}
              showEdges={showEdges} showVectors={showNormals && p.key === 'dual'}
              label={`${dimension}D ${p.key === 'dual' ? 'polar dual' : 'polytope'} ${p.name}`}
            />
            <p>{p.caption}</p>
          </div>
        ))}
      </div>
      {status}
      <p className="dualview-footnote">
        Convention: Δ* = {'{'}u : ⟨u, v⟩ ≥ −1 for every v ∈ Δ{'}'}. Each drawing turns about the centre of the smallest sphere
        enclosing the polytope; the circle is the outline of that sphere. The panels are scaled separately; lattice coordinates are unchanged.
        {showNormals && ' Gold rays in Δ* are the primitive facet normals of Δ.'}
        {footnote && <> {footnote}</>}
      </p>
    </section>
  );
}

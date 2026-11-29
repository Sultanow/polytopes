import { useEffect, useState } from 'react';
import PolytopeDualView from './PolytopeDualView.jsx';

const EMPTY = { edges: [], facets: [], facetCount: 0, certified: false, dualAvailable: false, dualVertices: [], dualEdges: [], dualFacets: [] };

/** 4D viewer: certifies facets, edges and the polar dual in a worker, then shows both in the shared viewer. */
export default function Polytope4DPoints({ vertices }) {
  const [geometry, setGeometry] = useState({ ...EMPTY, loading: true });
  useEffect(() => {
    const worker = new Worker(new URL('./polytope4dEdges.worker.js', import.meta.url), { type: 'module' });
    let alive = true;
    setGeometry({ ...EMPTY, loading: true });
    const timeout = setTimeout(() => {
      if (!alive) return;
      worker.terminate(); setGeometry({ ...EMPTY, reason: 'Geometry calculation timed out' });
    }, 12000);
    worker.onmessage = e => { if (!alive) return; clearTimeout(timeout); setGeometry({ ...e.data, loading: false }); worker.terminate(); };
    worker.onerror = () => { if (!alive) return; clearTimeout(timeout); setGeometry({ ...EMPTY, reason: 'Geometry worker failed' }); worker.terminate(); };
    worker.postMessage({ vertices });
    return () => { alive = false; clearTimeout(timeout); worker.terminate(); };
  }, [vertices]);

  const certified = geometry.certified;
  const hasDual = !!geometry.dualAvailable;
  const primal = { vertices, edges: certified ? geometry.edges : [], facets: certified ? geometry.facets : [] };
  const dual = hasDual ? { vertices: geometry.dualVertices, edges: geometry.dualEdges, facets: geometry.dualFacets } : null;

  return <>
    <PolytopeDualView
      className="cat4d-dualview" dimension={4} primal={primal} dual={dual} edgesToggle
      intro="Real 4D coordinates projected to 2D. Drag to rotate, or switch to True 4D to turn the polytope inside R⁴. Facets are 3D cells."
      status={<>
        {!geometry.loading && !hasDual && <p role="status" className="cat4d-dual-warning">The polar dual is not shown: {geometry.dualReason || geometry.reason || 'exact dual not available for this record'}. No unverified edges or facets are drawn.</p>}
        <p className="cat4d-hint" role="status">{geometry.loading ? 'Certifying 4D facet and edge incidence…' : certified ? `${geometry.edges.length} exact primal edges · ${geometry.facetCount} facets${hasDual ? ` · ${geometry.dualEdges.length} exact dual edges` : ''}` : geometry.reason || 'Geometry unavailable'}</p>
      </>}
      footnote="Polar coordinates, edges and facets are certified with exact integer arithmetic in a browser worker."
    />
    {hasDual && <details className="cat4d-dual-details"><summary>Exact polar vertices, edges and facets (JSON)</summary>
      <pre>{JSON.stringify({ dual_vertices: geometry.dualVertices, dual_edges: geometry.dualEdges, facets: geometry.facets, dual_facets: geometry.dualFacets }, null, 2)}</pre></details>}
  </>;
}

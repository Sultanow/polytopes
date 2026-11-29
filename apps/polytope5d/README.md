# polytopes.mathematics.art — viewer notes

All polytope drawings (3D, 4D and 5D) use one component:

| File | Role |
| --- | --- |
| `src/polytopeView.js` | Projection maths: centring, d×d orientation, perspective along the extra axes, convex hulls, facet ridges |
| `src/PolytopeCanvas.jsx` + `src/polytope-canvas.css` | The canvas with its toolbar (rotation mode and planes, facet display, reset) |
| `src/PolytopeDualView.jsx` | Δ and its polar dual Δ* side by side (linked rotation, normals, swap) — used on the 3D, 4D and 5D pages |

## Usage

- **3D view** (default): drag to orbit the camera.
- **True 4D / True 5D**: drag to apply orthogonal rotations in R⁴ or R⁵; horizontal drags use the plane under **↔**, vertical drags the plane under **↕**.
- **Facets**: *translucent* shows all facets as faint fills (in 3D lit faces, in 4D/5D each bounding facet as a soft volume); *one by one* highlights a single facet as a translucent solid, stepped with ‹ › or the `[` `]` keys.
- **Reset** restores the start view. Touch, stylus and arrow keys work (focus the canvas first).

## Projection

Display only — stored lattice coordinates are never changed:

1. Centre at (nearly) the centre of the smallest sphere enclosing the vertices; scale that sphere to the unit sphere.
2. Rotate with an orthogonal d×d matrix (accumulated Givens rotations).
3. For d > 3, perspective along x_d, …, x₄, rescaled so that the unit ball maps onto the unit ball.
4. Orbit camera and a mild 3D perspective.

The circle in every viewer is the outline of the enclosing sphere, so the drawing always stays inside it.

Facets are only drawn where they are known exactly: from the 3D catalogue, from the 5D records, or certified in the browser worker for 4D (`src/polytope4dEdges.mjs`).

## Tests and deploy

```powershell
cd apps/polytope5d
npm test
.\deploy.ps1
```

/**
 * Shared projection geometry for the polytope viewer (3D, 4D and 5D).
 *
 * Pipeline (display only – stored lattice coordinates are never changed):
 *   1. centre at the (approximate) centre of the smallest sphere enclosing the vertices
 *      and scale that sphere to the unit sphere;
 *   2. rotate with an orthogonal d×d matrix (accumulated Givens rotations);
 *   3. for d > 3: perspective along each extra axis, from x_d down to x_4, rescaled so
 *      that the image of the unit ball is again exactly the unit ball;
 *   4. orbit camera (yaw, pitch) and a mild 3D perspective onto the image plane.
 * The outline of the enclosing sphere is therefore a circle that contains the whole drawing
 * in every orientation: the reference circle shown in every viewer.
 */

/** Eye distance (in circumradii) for the perspective along x4, x5, … */
export const EXTRA_AXIS_EYE = 4;
/** Eye distance (in circumradii) of the 3D camera. */
export const CAMERA_EYE = 5;
/** Radius of the projected unit sphere in image-plane units (silhouette of the sphere). */
export const SPHERE_IMAGE_RADIUS = CAMERA_EYE / Math.sqrt(CAMERA_EYE ** 2 - 1);

function perspectiveDown(q) {
  for (let k = q.length - 1; k >= 3; k -= 1) {
    const factor = (EXTRA_AXIS_EYE - 1) / (EXTRA_AXIS_EYE - q[k]);
    for (let i = 0; i < k; i += 1) q[i] *= factor;
  }
  return Math.hypot(q[0], q[1], q[2]);
}

/**
 * Largest 3D radius that the extra-axis perspective produces from the unit sphere of R^d.
 * By symmetry only the radial part in x1..x3 and the extra coordinates matter; found by a
 * fine search over the sphere (d ≤ 5), so the projected unit ball is rescaled to exactly radius 1.
 */
export function extraAxisReach(dimension) {
  if (dimension <= 3) return 1;
  let best = 0;
  const steps = 720;
  for (let i = 0; i <= steps; i += 1) {
    const phi = (Math.PI * i) / steps; // angle from the x1..x3 part towards the extra axes
    for (let j = 0; j <= (dimension === 4 ? 0 : steps / 2); j += 1) {
      const psi = (2 * Math.PI * j) / (steps / 2);
      const extra = dimension === 4 ? [Math.cos(phi)] : [Math.cos(phi) * Math.cos(psi), Math.cos(phi) * Math.sin(psi)];
      best = Math.max(best, perspectiveDown([Math.abs(Math.sin(phi)), 0, 0, ...extra]));
    }
  }
  return best * 1.001; // grid search stays a hair below the supremum
}
// Precomputed with extraAxisReach (checked in polytopeView.test.js) to keep page start-up cheap.
const REACH = { 3: 1, 4: 0.77537, 5: 0.59275 };

/** All coordinate planes of R^d, e.g. "0-3" with label "x1–x4". */
export function planesFor(dimension) {
  const planes = [];
  for (let a = 0; a < dimension; a += 1) {
    for (let b = a + 1; b < dimension; b += 1) planes.push({ id: `${a}-${b}`, a, b, label: `x${a + 1}–x${b + 1}` });
  }
  return planes;
}

export function identityMatrix(dimension) {
  return Array.from({ length: dimension }, (_, i) => Array.from({ length: dimension }, (__, j) => Number(i === j)));
}

/** M ← R_ab(θ)·M: a rotation in the (a, b) coordinate plane of the current view. */
export function rotateInPlane(matrix, a, b, radians) {
  const n = matrix.length;
  if (!Number.isFinite(radians) || a === b || a < 0 || b < 0 || a >= n || b >= n) throw new Error('Invalid plane rotation');
  const c = Math.cos(radians);
  const s = Math.sin(radians);
  for (let k = 0; k < n; k += 1) {
    const x = matrix[a][k];
    const y = matrix[b][k];
    matrix[a][k] = c * x - s * y;
    matrix[b][k] = s * x + c * y;
  }
  return matrix;
}

export function applyMatrix(matrix, vector) {
  return matrix.map(row => row.reduce((sum, coefficient, i) => sum + coefficient * vector[i], 0));
}

// Generic starting views: no vertex sits behind another and the extra axes are visible.
const START_ROTATIONS = {
  4: [[0, 3, 0.48], [1, 3, 0.31], [2, 3, 0.23], [0, 1, 0.14], [0, 2, 0.17], [1, 2, 0.10]],
  5: [[0, 3, 0.15], [1, 4, 0.8], [2, 4, 0.32], [0, 2, -0.1], [1, 3, 0.3]],
};
const START_ORBIT = { 3: { yaw: -0.48, pitch: 0.3 }, 4: { yaw: 0.4, pitch: 0.18 }, 5: { yaw: 0, pitch: 0 } };
/** Planes for dragging in "true nD" mode: horizontal and vertical. */
export const DEFAULT_DRAG_PLANES = { 4: ['0-3', '1-3'], 5: ['0-3', '1-4'] };
/** Planes used by the slow automatic rotation. */
export const AUTOPLAY_PLANES = { 3: [], 4: [[0, 3, 0.21], [1, 2, 0.08]], 5: [[0, 3, 0.23], [1, 4, 0.17], [2, 4, 0.13]] };

export function startOrientation(dimension) {
  const matrix = identityMatrix(dimension);
  for (const [a, b, angle] of START_ROTATIONS[dimension] ?? []) rotateInPlane(matrix, a, b, angle);
  return matrix;
}

/** View state shared by linked viewers: orientation in R^d, orbit camera, change counter. */
export function createViewController(dimension) {
  return { dimension, orientation: startOrientation(dimension), orbit: { ...(START_ORBIT[dimension] ?? { yaw: 0, pitch: 0 }) }, version: 0 };
}

export function resetViewController(controller) {
  const fresh = createViewController(controller.dimension);
  controller.orientation = fresh.orientation;
  controller.orbit = fresh.orbit;
  controller.version += 1;
}

export function copyViewController(controller) {
  return { dimension: controller.dimension, orientation: controller.orientation.map(row => [...row]), orbit: { ...controller.orbit }, version: 0 };
}

/**
 * Centre of (nearly) the smallest enclosing sphere: Bădoiu–Clarkson iteration, which moves the
 * centre a shrinking step towards the currently farthest point (error ≈ 1/√steps of the radius).
 */
export function enclosingSphereCentre(vertices, steps = 2000) {
  const c = [...vertices[0]];
  for (let k = 1; k <= steps; k += 1) {
    let far = vertices[0]; let distance = -1;
    for (const v of vertices) {
      const d = v.reduce((sum, x, i) => sum + (x - c[i]) ** 2, 0);
      if (d > distance) { distance = d; far = v; }
    }
    for (let i = 0; i < c.length; i += 1) c[i] += (far[i] - c[i]) / (k + 1);
  }
  return c;
}

/**
 * Centre and scale for display. 'sphere' (default): centre of the smallest enclosing sphere,
 * so the drawing fills the reference circle in every orientation; 'origin': rotate about the
 * origin; 'centroid': mean of the vertices.
 */
export function normalizeVertices(vertices, center = 'sphere') {
  if (!Array.isArray(vertices) || vertices.length === 0) return { points: [], origin: null };
  const dimension = vertices[0].length;
  const c = center === 'centroid'
    ? Array.from({ length: dimension }, (_, i) => vertices.reduce((sum, v) => sum + v[i], 0) / vertices.length)
    : center === 'origin' ? Array(dimension).fill(0) : enclosingSphereCentre(vertices);
  const radius = Math.max(1e-12, ...vertices.map(v => Math.hypot(...v.map((x, i) => x - c[i]))));
  return {
    points: vertices.map(v => v.map((x, i) => (x - c[i]) / radius)),
    origin: c.map(x => (x === 0 ? 0 : -x / radius)),
  };
}

/** Project one normalised point; returns image-plane coordinates (|x|,|y| ≤ SPHERE_IMAGE_RADIUS) and depth. */
export function projectPoint(point, orientation, orbit) {
  const q = applyMatrix(orientation, point);
  perspectiveDown(q);
  const reach = REACH[q.length] ?? 1;
  const [x, y, z] = [q[0] / reach, q[1] / reach, q[2] / reach];
  const cy = Math.cos(orbit.yaw);
  const sy = Math.sin(orbit.yaw);
  const cp = Math.cos(orbit.pitch);
  const sp = Math.sin(orbit.pitch);
  const rx = x * cy + z * sy;
  const z1 = z * cy - x * sy;
  const ry = y * cp - z1 * sp;
  const depth = y * sp + z1 * cp; // towards the viewer is positive
  const f = CAMERA_EYE / (CAMERA_EYE - depth);
  return { x: rx * f, y: ry * f, depth, space: [rx, ry, depth] };
}

/** Convex hull (Andrew's monotone chain) of 2D points {x, y}; returns the hull in order. */
export function convexHull(points) {
  const p = [...points].sort((a, b) => a.x - b.x || a.y - b.y);
  if (p.length < 3) return p;
  const cross = (o, a, b) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  const lower = [];
  for (const point of p) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], point) <= 1e-12) lower.pop();
    lower.push(point);
  }
  const upper = [];
  for (let i = p.length - 1; i >= 0; i -= 1) {
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p[i]) <= 1e-12) upper.pop();
    upper.push(p[i]);
  }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
}

/**
 * Facets of a facet F (its ridges): the inclusion-maximal sets F ∩ G, G ≠ F.
 * Every ridge of a polytope is the intersection of exactly two facets, and every other
 * non-empty F ∩ G is a lower-dimensional face contained in a ridge.
 */
export function facetRidges(facets, index, minimumSize = 3) {
  const own = new Set(facets[index]);
  const candidates = [];
  facets.forEach((other, j) => {
    if (j === index) return;
    const common = other.filter(v => own.has(v));
    if (common.length >= minimumSize) candidates.push(common.sort((a, b) => a - b));
  });
  const unique = [...new Map(candidates.map(c => [c.join(','), c])).values()];
  return unique.filter(c => !unique.some(d => d !== c && d.length > c.length && c.every(v => d.includes(v))));
}

/** Facets of a reflexive polytope from its polar dual: F_u = { v : ⟨u, v⟩ = −1 } (exact integers). */
export function facetsFromPolar(vertices, dualVertices) {
  return dualVertices.map(u => vertices.flatMap((v, i) => (u.reduce((s, x, k) => s + x * v[k], 0) === -1 ? [i] : [])));
}

/** Demo shown before a 5D record is chosen: the cube [−1, 1]^5 (32 vertices, 80 edges, 10 facets). */
export const hypercube5D = (() => {
  const vertices = Array.from({ length: 32 }, (_, i) => Array.from({ length: 5 }, (__, d) => ((i >> d) & 1 ? 1 : -1)));
  const edges = [];
  for (let i = 0; i < 32; i += 1) for (let d = 0; d < 5; d += 1) if (i < (i ^ (1 << d))) edges.push([i, i ^ (1 << d)]);
  const facets = [];
  for (let d = 0; d < 5; d += 1) for (const sign of [-1, 1]) facets.push(vertices.flatMap((v, i) => (v[d] === sign ? [i] : [])));
  return { vertices, edges, facets };
})();

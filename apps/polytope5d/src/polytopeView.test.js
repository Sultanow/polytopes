import test from 'node:test';
import assert from 'node:assert/strict';
import {
  SPHERE_IMAGE_RADIUS, applyMatrix, extraAxisReach, convexHull, createViewController, facetRidges, facetsFromPolar,
  hypercube5D, identityMatrix, normalizeVertices, planesFor, projectPoint, rotateInPlane, startOrientation,
} from './polytopeView.js';

const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
const close = (a, b, eps = 1e-9) => assert.ok(Math.abs(a - b) < eps, `${a} != ${b}`);

test('coordinate planes: 3 in R3, 6 in R4, 10 in R5', () => {
  assert.equal(planesFor(3).length, 3);
  assert.equal(planesFor(4).length, 6);
  assert.equal(planesFor(5).length, 10);
  assert.equal(planesFor(5).find(p => p.id === '1-4').label, 'x2–x5');
});

test('a 90° Givens rotation acts in its plane only', () => {
  const m = identityMatrix(5);
  rotateInPlane(m, 0, 3, Math.PI / 2);
  const p = applyMatrix(m, [1, 2, 3, 4, 5]);
  close(p[0], -4); close(p[3], 1); close(p[1], 2); close(p[2], 3); close(p[4], 5);
});

test('accumulated rotations stay orthogonal in every dimension', () => {
  for (const d of [3, 4, 5]) {
    const m = startOrientation(d);
    const planes = planesFor(d);
    for (let k = 0; k < 2000; k += 1) rotateInPlane(m, planes[k % planes.length].a, planes[k % planes.length].b, Math.sin(k) * 0.01);
    const a = Array.from({ length: d }, (_, i) => i + 1);
    const b = Array.from({ length: d }, (_, i) => (i * 7) % 5 - 2);
    close(dot(applyMatrix(m, a), applyMatrix(m, b)), dot(a, b), 1e-8);
    close(dot(applyMatrix(m, a), applyMatrix(m, a)), dot(a, a), 1e-8);
  }
});

test('normalisation: origin mode keeps the origin fixed; sphere mode centres a lopsided polytope', () => {
  const simplex = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [-1, -1, -1, -1]];
  const { points, origin } = normalizeVertices(simplex, 'origin');
  assert.deepEqual(origin, [0, 0, 0, 0]);
  close(Math.max(...points.map(p => Math.hypot(...p))), 1);
  // 3D catalogue #100: one vertex far from the origin
  const lopsided = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, -1, -1], [-3, -2, 0]];
  const centred = normalizeVertices(lopsided);
  close(Math.max(...centred.points.map(p => Math.hypot(...p))), 1);
  assert.ok(Math.hypot(...centred.origin) > 0.2, 'the centre moves away from the origin');
  const spread = centred.points.map(p => Math.hypot(...p));
  assert.ok(spread.filter(r => r > 0.97).length >= 2, 'the enclosing sphere touches at least two vertices');
});

test('precomputed reach constants match the search', () => {
  close(extraAxisReach(4), 0.77537, 2e-5);
  close(extraAxisReach(5), 0.59275, 2e-5);
});

test('the reference circle is tight: some unit vector reaches it in 4D and 5D', () => {
  for (const d of [4, 5]) {
    const c = createViewController(d);
    c.orientation = identityMatrix(d); c.orbit = { yaw: 0, pitch: 0 };
    let best = 0;
    for (let k = 0; k < 20000; k += 1) {
      const p = Array.from({ length: d }, (_, i) => Math.sin(k * 0.731 * (i + 1) + i));
      const n = Math.hypot(...p);
      const image = projectPoint(p.map(x => x / n), c.orientation, c.orbit);
      best = Math.max(best, Math.hypot(...image.space.slice(0, 3)));
    }
    assert.ok(best > 0.95 && best <= 1 + 1e-9, `d=${d}: ${best}`);
  }
});

test('every projected vertex lies inside the reference circle (the image of the unit sphere)', () => {
  for (const d of [3, 4, 5]) {
    const controller = createViewController(d);
    for (let k = 0; k < 400; k += 1) {
      const p = Array.from({ length: d }, (_, i) => Math.sin(k * (i + 1.3) + 0.7));
      const n = Math.hypot(...p);
      const unit = p.map(x => x / n);
      controller.orbit = { yaw: k * 0.07, pitch: Math.sin(k) * 1.4 };
      const image = projectPoint(unit, controller.orientation, controller.orbit);
      assert.ok(Math.hypot(image.x, image.y) <= SPHERE_IMAGE_RADIUS + 1e-9, `d=${d}, k=${k}`);
    }
  }
});

test('projection does not mutate the input', () => {
  const original = [0.1, 0.2, 0.3, 0.4, 0.5];
  const c = createViewController(5);
  projectPoint(original, c.orientation, c.orbit);
  assert.deepEqual(original, [0.1, 0.2, 0.3, 0.4, 0.5]);
});

test('convex hull drops interior points and returns the outline in order', () => {
  const hull = convexHull([{ x: 0, y: 0 }, { x: 2, y: 0 }, { x: 2, y: 2 }, { x: 0, y: 2 }, { x: 1, y: 1 }, { x: 1, y: 0 }]);
  assert.equal(hull.length, 4);
  assert.ok(!hull.some(p => p.x === 1 && p.y === 1));
});

test('5-cube demo: 32 vertices, 80 edges, 10 facets; each facet (a 4-cube) has 8 ridges', () => {
  assert.equal(hypercube5D.vertices.length, 32);
  assert.equal(hypercube5D.edges.length, 80);
  assert.equal(hypercube5D.facets.length, 10);
  const ridges = facetRidges(hypercube5D.facets, 0);
  assert.equal(ridges.length, 8);
  assert.ok(ridges.every(r => r.length === 8));
});

test('facets from the polar dual match the 5-cube facets', () => {
  const cross = [];
  for (let i = 0; i < 5; i += 1) for (const s of [-1, 1]) cross.push(Array.from({ length: 5 }, (_, k) => (k === i ? s : 0)));
  const facets = facetsFromPolar(hypercube5D.vertices, cross).map(f => f.join(',')).sort();
  assert.deepEqual(facets, hypercube5D.facets.map(f => f.join(',')).sort());
});

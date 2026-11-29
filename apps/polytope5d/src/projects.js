import cardPolytope from './assets/home/card-polytope.svg';
import cardSpectral from './assets/home/card-spectral.svg';
import cardCollatz from './assets/home/card-collatz.svg';

/**
 * Research applications of mathematics.art – one entry per sub-site.
 * This list is the only place where projects are linked from the main site:
 * the "Projects" cards on the start page are rendered from it.
 *
 * status 'live'    → the card links to the sub-site
 * status 'planned' → the card is shown as "In preparation" without a link
 *
 * Adding an application: add an entry here (plus a card motif in src/assets/home/,
 * see scripts/generate_home_motifs.py) and route its subdomain in docker-compose.yml.
 */
export const projects = [
  {
    key: 'polytopes',
    title: 'Polytopes',
    text: 'An interactive atlas of reflexive lattice polytopes, from the 16 reflexive polygons to five dimensions.',
    url: 'https://polytopes.mathematics.art',
    status: 'live',
    visual: cardPolytope,
  },
  {
    key: 'spectral',
    title: 'Spectral Geometry',
    text: 'Recovering shapes from eigenvalues: rectangles, boxes and ellipsoids with certified numerical spectra.',
    url: 'https://spectral.mathematics.art',
    status: 'planned',
    visual: cardSpectral,
  },
  {
    key: 'collatz',
    title: 'Collatz Dynamics',
    text: 'Cycles, basins and predecessor structure of Collatz-type maps.',
    url: 'https://collatz.mathematics.art',
    status: 'planned',
    visual: cardCollatz,
  },
];

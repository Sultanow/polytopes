import SiteHeader from './SiteHeader.jsx';
import HomeFooter from './HomeFooter.jsx';
import { homeNavLinks } from './homeNav.js';
import './mathematics-home.css';
import './publications.css';

const NewformsTitle = () => (
  <>A short note on inadmissible coefficients of weight 2 and 2<i>k</i>+1 newforms</>
);

const EllipticTitle = () => (
  <>On Families of Elliptic Curves <i>E</i><sub>p,q</sub>: <i>y</i><sup>2</sup> = <i>x</i><sup>3</sup> − <i>pqx</i> That Intersect the Same Line <i>L</i><sub>a,b</sub>: <i>y</i> = (<i>a</i>/<i>b</i>)<i>x</i> of Rational Slope</>
);

// Newest first. Sources: publisher pages (MDPI, Springer Nature, World Scientific, Springer) and arXiv.
const publications = [
  {
    year: 2026, kind: 'Journal article',
    title: 'Classification of Five-Dimensional Reflexive Polytopes Arising from Single Weight Systems',
    authors: ['Andreas Hatziiliou', 'Eldar Sultanow', 'Malik Amir'],
    venue: 'AppliedMath', details: '6 (11), 194',
    links: [{ label: 'DOI', href: 'https://doi.org/10.3390/appliedmath6110194', text: '10.3390/appliedmath6110194' }],
  },
  {
    year: 2026, kind: 'Journal article',
    title: 'Hearing Ellipsoids: A Benchmark of Krylov, Spectral Galerkin, and Filter Diagonalization Eigensolvers',
    authors: ['Eldar Sultanow', 'Andreas Hatziiliou', 'Leonhard Faubel-Teich', 'Malik Amir'],
    venue: 'AppliedMath', details: '6 (11), 179',
    links: [{ label: 'DOI', href: 'https://doi.org/10.3390/appliedmath6110179', text: '10.3390/appliedmath6110179' }],
  },
  {
    year: 2026, kind: 'Journal article',
    title: 'Hearing the Edges: Recovering a 3D Rectangular Box from Dirichlet Eigenvalues',
    authors: ['Eldar Sultanow', 'Andreas Hatziiliou', 'Cornelius May', 'Nane Kratzke'],
    venue: 'Axioms', details: '15 (4), 284',
    links: [{ label: 'DOI', href: 'https://doi.org/10.3390/axioms15040284', text: '10.3390/axioms15040284' }],
  },
  {
    year: 2026, kind: 'Journal article',
    title: <EllipticTitle />,
    authors: ['Eldar Sultanow', 'Anja Jeschke', 'Amir Darwish Tfiha', 'Madjid Tehrani', 'William J. Buchanan'],
    venue: 'AppliedMath', details: '6 (1), 14',
    links: [{ label: 'DOI', href: 'https://doi.org/10.3390/appliedmath6010014', text: '10.3390/appliedmath6010014' }],
  },
  {
    year: 2025, kind: 'Preprint',
    title: 'Hearing the Sides: Recovering a Planar Rectangle from Eigenvalues',
    authors: ['Eldar Sultanow', 'Andreas Hatziiliou'],
    venue: 'arXiv', details: '2511.23047 [math.SP]',
    links: [{ label: 'arXiv', href: 'https://arxiv.org/abs/2511.23047', text: 'arXiv:2511.23047' }],
  },
  {
    year: 2024, kind: 'Journal article',
    title: 'Diophantine imaging reveals the broken symmetry of sums of integer cubes',
    authors: ['Eldar Sultanow', 'Max Henkel', 'Idriss J. Aberkane'],
    venue: 'Scientific Reports', details: '14, 16',
    links: [{ label: 'DOI', href: 'https://doi.org/10.1038/s41598-023-49960-y', text: '10.1038/s41598-023-49960-y' }],
  },
  {
    year: 2023, kind: 'Journal article',
    title: 'Machine Learning Class Numbers of Real Quadratic Fields',
    authors: ['Malik Amir', 'Yang-Hui He', 'Kyu-Hwan Lee', 'Thomas Oliver', 'Eldar Sultanow'],
    venue: 'International Journal of Data Science in the Mathematical Sciences', details: '1 (2), 107–134',
    links: [{ label: 'DOI', href: 'https://doi.org/10.1142/S2810939223500016', text: '10.1142/S2810939223500016' }],
  },
  {
    year: 2023, kind: 'Journal article',
    title: <NewformsTitle />,
    authors: ['Malik Amir', 'Andreas Hatziiliou'],
    venue: 'Annales mathématiques du Québec', details: '47, 389–402',
    links: [{ label: 'DOI', href: 'https://doi.org/10.1007/s40316-021-00168-4', text: '10.1007/s40316-021-00168-4' }],
  },
  {
    year: 2022, kind: 'Journal article',
    title: 'Rotating Binaries',
    authors: ['Anant Gupta', 'Idriss J. Aberkane', 'Sourangshu Ghosh', 'Adrian Abold', 'Alexander Rahn', 'Eldar Sultanow'],
    venue: 'AppliedMath', details: '2 (1), 104–117',
    links: [{ label: 'DOI', href: 'https://doi.org/10.3390/appliedmath2010005', text: '10.3390/appliedmath2010005' }],
  },
  {
    year: 2021, kind: 'Journal article',
    title: 'An Algorithm for Linearizing the Collatz Convergence',
    authors: ['Alexander Rahn', 'Eldar Sultanow', 'Max Henkel', 'Sourangshu Ghosh', 'Idriss J. Aberkane'],
    venue: 'Mathematics', details: '9 (16), 1898',
    links: [{ label: 'DOI', href: 'https://doi.org/10.3390/math9161898', text: '10.3390/math9161898' }],
  },
];

const byYear = publications.reduce((groups, p) => {
  (groups[p.year] ||= []).push(p);
  return groups;
}, {});
const years = Object.keys(byYear).map(Number).sort((a, b) => b - a);

function Authors({ names }) {
  return <p className="pub-authors">{names.join(', ')}</p>;
}

export default function Publications() {
  return (
    <div className="math-root pub-root">
      <SiteHeader links={homeNavLinks} active="publications" />
      <main>
        <section className="pub-hero math-container" aria-labelledby="pub-title">
          <p className="math-overline">RESEARCH</p>
          <h1 id="pub-title" className="pub-title">Publications</h1>
          <p className="pub-lead">Journal articles and preprints on lattice polytopes, spectral geometry, number theory and computational mathematics.</p>
        </section>

        <section className="pub-list math-container" aria-label="Publications by year">
          {years.map(year => (
            <div className="pub-year" key={year}>
              <h2 className="pub-year-label">{year}</h2>
              <ol className="pub-entries">
                {byYear[year].map((p, i) => (
                  <li className="pub-entry" key={i}>
                    <p className="pub-kind">{p.kind}</p>
                    <h3 className="pub-entry-title">{p.title}</h3>
                    <Authors names={p.authors} />
                    <p className="pub-venue"><em>{p.venue}</em> {p.details}{p.kind === 'Journal article' ? ` (${p.year})` : ''}</p>
                    <p className="pub-links">
                      {p.links.map(l => (
                        <a key={l.href} href={l.href} target="_blank" rel="noreferrer"><span>{l.label}</span>{l.text} ↗</a>
                      ))}
                    </p>
                  </li>
                ))}
              </ol>
            </div>
          ))}
        </section>
      </main>
      <HomeFooter />
    </div>
  );
}

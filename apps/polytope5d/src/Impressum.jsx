import { useEffect } from 'react';
import SiteHeader from './SiteHeader.jsx';
import HomeFooter from './HomeFooter.jsx';
import './mathematics-home.css';
import './impressum.css';
import eldarTeam from './assets/home/eldar-team.webp';
import malikTeam from './assets/home/malik-team.webp';
import andreasTeam from './assets/home/andreas-team.webp';

const atlas = 'https://polytopes.mathematics.art';
const navLinks = [
  { key: 'polytopes', label: 'Polytopes', href: atlas },
  { key: 'projects', label: 'Projects', href: '/#projects' },
  { key: 'about', label: 'About', href: '/#about' },
];

const collaborators = [
  { key: 'malik', name: 'Malik Amir', place: 'Longueuil, Quebec', country: 'Canada', image: malikTeam },
  { key: 'andreas', name: 'Andreas Hatziiliou', place: 'Laval, Quebec', country: 'Canada', image: andreasTeam },
];

/** Keeps the legal notice (with a private address) out of search indexes. */
function useNoIndex() {
  useEffect(() => {
    const meta = document.createElement('meta');
    meta.name = 'robots';
    meta.content = 'noindex, follow';
    document.head.appendChild(meta);
    return () => meta.remove();
  }, []);
}

function Orbits() {
  return (
    <svg className="imp-orbits" viewBox="0 0 600 420" aria-hidden="true" focusable="false">
      <defs>
        <linearGradient id="imp-ring" x1="0" y1="0" x2="600" y2="0" gradientUnits="userSpaceOnUse">
          <stop offset="0" stopColor="#33d7f0" stopOpacity="0" />
          <stop offset=".45" stopColor="#33d7f0" stopOpacity=".45" />
          <stop offset="1" stopColor="#5fe3f5" stopOpacity=".7" />
        </linearGradient>
        <radialGradient id="imp-node"><stop offset="0" stopColor="#effdff" /><stop offset=".25" stopColor="#7febfa" stopOpacity=".75" /><stop offset="1" stopColor="#33d7f0" stopOpacity="0" /></radialGradient>
      </defs>
      <circle cx="420" cy="250" r="230" fill="none" stroke="url(#imp-ring)" strokeWidth="1.2" />
      <circle cx="420" cy="250" r="170" fill="none" stroke="url(#imp-ring)" strokeWidth="1" opacity=".45" />
      <path d="M150 150 A300 300 0 0 1 330 30" fill="none" stroke="#5fe3f5" strokeOpacity=".65" strokeWidth="2" strokeLinecap="round" strokeDasharray="0 9" />
      <circle cx="330" cy="30" r="13" fill="url(#imp-node)" />
      <circle cx="600" cy="140" r="9" fill="url(#imp-node)" opacity=".7" />
    </svg>
  );
}

export default function Impressum() {
  useNoIndex();
  return (
    <div className="math-root imp-root">
      <SiteHeader links={navLinks} />
      <main>
        <section className="imp-hero math-container" aria-labelledby="imp-title">
          <Orbits />
          <p className="math-overline">LEGAL INFORMATION</p>
          <h1 id="imp-title" className="imp-title">Legal Notice</h1>
          <p className="imp-lead">Information pursuant to § 5 DDG and § 18 (2) MStV (German law)</p>
        </section>

        <section className="imp-provider math-container" aria-label="Contact">
          <figure className="imp-portrait imp-portrait--lg">
            <img src={eldarTeam} alt="Portrait of Eldar Sultanow" width="520" height="520" decoding="async" />
          </figure>
          <div className="imp-provider-body">
            <h2>Dr. Eldar Sultanow</h2>
            <address>
              Hofer Str. 19<br />
              95183 Zedtwitz<br />
              Germany
            </address>
            <dl className="imp-contact">
              <div><dt>E-Mail</dt><dd><a href="mailto:mail@sultanow.de">mail@sultanow.de</a></dd></div>
              <div><dt>Phone</dt><dd><a href="tel:+491777982193">+49 177 7982193</a></dd></div>
            </dl>
          </div>
        </section>

        <section className="imp-team math-container" aria-label="Team">
          <div className="imp-team-grid">
            {collaborators.map(({ key, name, place, country, image }) => (
              <article className="imp-person" key={key}>
                <figure className="imp-portrait imp-portrait--sm">
                  <img src={image} alt={`Portrait of ${name}`} width="520" height="520" loading="lazy" decoding="async" />
                </figure>
                <div>
                  <h3>{name}</h3>
                  <p>{place}<br />{country}</p>
                </div>
              </article>
            ))}
          </div>
        </section>

        <section className="imp-notes math-container" aria-label="Notes">
          <div>
            <h3>Responsible for content under § 18 (2) MStV</h3>
            <p>Dr. Eldar Sultanow, address as above.</p>
          </div>
          <div>
            <h3>Liability for links</h3>
            <p>This website contains links to external third-party websites whose content we have no control over. The respective provider or operator is always responsible for the content of linked pages. If we become aware of any legal infringement, we will remove such links immediately.</p>
          </div>
          <div>
            <h3>Copyright</h3>
            <p>Texts, graphics, visualisations and portraits on this website are protected by copyright. Any use beyond the limits of copyright law requires prior consent. The source code is available on <a href="https://github.com/Sultanow/polytopes" target="_blank" rel="noreferrer">GitHub</a>.</p>
          </div>
        </section>
      </main>
      <HomeFooter />
    </div>
  );
}

import { useEffect } from 'react';
import SiteHeader from './SiteHeader.jsx';
import SiteFooter from './SiteFooter.jsx';
import { projects } from './projects.js';
import { homeNavLinks } from './homeNav.js';
import './mathematics-home.css';

// Imported (not in public/) so Vite emits them under /assets/ with hashed names:
// the Traefik router for mathematics.art only forwards whitelisted paths such as /assets/.
import eldarHero from './assets/home/eldar-hero.webp';
import malikHero from './assets/home/malik-hero.webp';
import andreasHero from './assets/home/andreas-hero.webp';
import eldarTeam from './assets/home/eldar-team.webp';
import malikTeam from './assets/home/malik-team.webp';
import andreasTeam from './assets/home/andreas-team.webp';
import heroIcosahedron from './assets/home/hero-icosahedron.svg';
import heroMesh from './assets/home/hero-mesh.svg';



const people = [
  {
    key: 'eldar', name: 'Eldar Sultanow', image: eldarTeam,
    affiliation: 'Capgemini · University of Potsdam',
    bio: 'Eldar is an enterprise architect at Capgemini and research-affiliated with the University of Potsdam, where he received his doctorate. His mathematical work covers inverse spectral problems, Collatz-type dynamics and large-scale computational experiments.',
  },
  {
    key: 'malik', name: 'Malik Amir', image: malikTeam,
    affiliation: 'Université de Montréal',
    bio: 'Malik studied mathematics at McGill and EPFL, where his master’s thesis examined machine learning of ideal class groups and Tate–⁠Shafarevich groups. His research connects modular forms, elliptic curves and L-functions with machine learning; he is currently completing his medical degree in Montréal.',
  },
  {
    key: 'andreas', name: 'Andreas Hatziiliou', image: andreasTeam,
    affiliation: 'Savoir-faire Linux',
    bio: 'Andreas holds an M.Sc. in Mathematics from the University of British Columbia, where he studied elliptic curves of prime conductor in connection with the Birch–⁠Swinnerton-Dyer conjecture. He works on number theory and spectral geometry alongside his job as an embedded systems engineer.',
  },
];

// Hero cut-outs are pre-normalised (same face scale, eyes on one line, face centred),
// so the three slots below only differ in horizontal position and stacking order.
const heroPeople = [
  { key: 'eldar', name: 'Eldar', image: eldarHero, slot: 'left' },
  { key: 'malik', name: 'Malik', image: malikHero, slot: 'center' },
  { key: 'andreas', name: 'Andreas', image: andreasHero, slot: 'right' },
];

function HeroOrbits() {
  // Stage coordinates: 1000 × 680. The trio's faces sit at x = 230 / 500 / 770, eyes at y ≈ 330.
  return (
    <svg className="math-hero-orbits" viewBox="0 0 1000 680" aria-hidden="true" focusable="false">
      <defs>
        <radialGradient id="mh-disc" cx="500" cy="400" r="345" gradientUnits="userSpaceOnUse">
          <stop offset="0" stopColor="#33d7f0" stopOpacity=".085" />
          <stop offset=".62" stopColor="#33d7f0" stopOpacity=".035" />
          <stop offset="1" stopColor="#33d7f0" stopOpacity="0" />
        </radialGradient>
        <linearGradient id="mh-ring" x1="0" y1="60" x2="0" y2="560" gradientUnits="userSpaceOnUse">
          <stop offset="0" stopColor="#5fe3f5" stopOpacity=".85" />
          <stop offset=".55" stopColor="#33d7f0" stopOpacity=".38" />
          <stop offset="1" stopColor="#33d7f0" stopOpacity="0" />
        </linearGradient>
        <linearGradient id="mh-outer" x1="60" y1="0" x2="1000" y2="0" gradientUnits="userSpaceOnUse">
          <stop offset="0" stopColor="#33d7f0" stopOpacity="0" />
          <stop offset=".3" stopColor="#33d7f0" stopOpacity=".5" />
          <stop offset=".75" stopColor="#5fe3f5" stopOpacity=".7" />
          <stop offset="1" stopColor="#33d7f0" stopOpacity=".18" />
        </linearGradient>
        <radialGradient id="mh-node">
          <stop offset="0" stopColor="#effdff" />
          <stop offset=".25" stopColor="#7febfa" stopOpacity=".75" />
          <stop offset="1" stopColor="#33d7f0" stopOpacity="0" />
        </radialGradient>
      </defs>

      {/* the circle the portraits sit in */}
      <circle cx="500" cy="400" r="345" fill="url(#mh-disc)" />
      <circle cx="500" cy="400" r="345" stroke="url(#mh-ring)" strokeWidth="1.5" fill="none" />
      <circle cx="500" cy="400" r="282" stroke="url(#mh-ring)" strokeWidth="1" fill="none" opacity=".35" />

      {/* sweeping outer orbit, from the upper left over the top down the right side */}
      <path d="M115 286 A440 440 0 1 1 953.5 550.5" stroke="url(#mh-outer)" strokeWidth="1.3" fill="none" />
      {/* dotted segment leading into the ring */}
      <path d="M124 263 A400 400 0 0 1 300 54" stroke="#5fe3f5" strokeOpacity=".7" strokeWidth="2.2"
        strokeLinecap="round" strokeDasharray="0 9" fill="none" />

      <circle cx="300" cy="54" r="16" fill="url(#mh-node)" />
      <circle cx="760" cy="19" r="11" fill="url(#mh-node)" opacity=".8" />
      <circle cx="953.5" cy="550.5" r="9" fill="url(#mh-node)" opacity=".6" />
    </svg>
  );
}

// The page is rendered by JavaScript, so the browser's own jump to "/#projects" or "/#about"
// (coming from another page) happens before the section exists. Jump there once it is rendered
// and again when fonts and images have settled, unless the reader has started scrolling.
function useScrollToHash() {
  useEffect(() => {
    const id = decodeURIComponent(window.location.hash.slice(1));
    if (!id) return undefined;
    let userScrolled = false;
    const stop = () => { userScrolled = true; };
    const jump = () => { if (!userScrolled) document.getElementById(id)?.scrollIntoView({ block: 'start' }); };
    const events = ['wheel', 'touchstart', 'keydown'];
    jump();
    events.forEach((e) => window.addEventListener(e, stop, { passive: true }));
    document.fonts?.ready.then(jump);
    if (document.readyState !== 'complete') window.addEventListener('load', jump, { once: true });
    else requestAnimationFrame(jump);
    return () => {
      userScrolled = true;
      events.forEach((e) => window.removeEventListener(e, stop));
      window.removeEventListener('load', jump);
    };
  }, []);
}

export default function MathematicsHome() {
  useScrollToHash();
  return (
    <div className="math-root">
      <SiteHeader links={homeNavLinks} />

      <main>
        <section className="math-hero" aria-labelledby="math-title">
          <div className="math-hero-bg" aria-hidden="true">
            <img className="math-hero-mesh" src={heroMesh} alt="" decoding="async" />
          </div>

          <div className="math-hero-inner">
            <img className="math-hero-ico" src={heroIcosahedron} alt="" aria-hidden="true" decoding="async" />

            <div className="math-hero-copy">
              <h1 id="math-title" className="math-wordtitle">mathematics<span className="math-wordtitle-dot">.</span>art</h1>
              <p className="math-intro">Mathematical visualization, computation, and research tools.</p>
            </div>

            <div className="math-hero-stage" role="img" aria-label="Portraits of Eldar, Malik and Andreas">
              <HeroOrbits />
              {heroPeople.map(({ key, image, slot }) => (
                <div className={`math-hero-photo math-hero-photo--${slot}`} key={key}>
                  <img src={image} alt="" width="880" height="821" loading="eager" decoding="async"
                    fetchPriority={slot === 'center' ? 'high' : 'auto'} />
                </div>
              ))}
            </div>
          </div>
        </section>

        <section id="projects" className="math-section math-section--projects math-container" aria-label="Projects">
          <div className="math-project-grid math-project-grid--triple">
            {projects.map(({ key, title, text, url, status, visual }) => {
              const live = status === 'live';
              const Card = live ? 'a' : 'div';
              return (
                <Card className={`math-project-card${live ? '' : ' is-planned'}`} key={key} {...(live ? { href: url } : {})}>
                  <div className="math-card-visual" aria-hidden="true">
                    <img src={visual} alt="" loading="lazy" decoding="async" />
                  </div>
                  <div className="math-card-copy">
                    <h3>{title}</h3>
                    <p>{text}</p>
                    {live
                      ? <span className="math-card-arrow" aria-hidden="true">→</span>
                      : <span className="math-card-status">In preparation</span>}
                  </div>
                </Card>
              );
            })}
          </div>
        </section>

        <section id="team" className="math-section math-container" aria-labelledby="math-team-title">
          <div className="math-section-heading"><p className="math-overline">THE PEOPLE</p><h2 id="math-team-title">Curiosity is collaborative.</h2><p>Three collaborators, a shared fascination for computational mathematics.</p></div>
          <div className="math-team-grid">
            {people.map(({ key, name, image, affiliation, bio }) => (
              <figure className="math-person" key={key}>
                <div className="math-portrait"><img src={image} alt={`Portrait of ${name}`} width="520" height="520" loading="lazy" decoding="async" /></div>
                <figcaption>
                  <strong>{name}</strong>
                  <span className="math-person-affiliation">{affiliation}</span>
                  <p className="math-person-bio">{bio}</p>
                </figcaption>
              </figure>
            ))}
          </div>
        </section>

        <section id="about" className="math-about">
          <div className="math-container math-about-inner">
            <p className="math-overline">ABOUT</p>
            <h2>Data and software<br/><em>behind our publications.</em></h2>
            <div><p>This site makes the datasets, visualisations and computations from our papers accessible: searchable classifications, geometric visualisations and reproducible experiments.</p></div>
          </div>
        </section>
      </main>

      <SiteFooter />
    </div>
  );
}

import './site-footer.css';

const year = new Date().getFullYear();

/**
 * Shared footer for mathematics.art and all its sub-sites.
 * It carries only site-wide meta links; navigation lives in the header
 * (main site: Projects · Publications · About, sub-sites: their own sections).
 */
export default function SiteFooter() {
  return (
    <footer className="ma-footer">
      <span>© {year} mathematics.art</span>
      <span className="ma-footer-tagline">Research · Geometry · Visualisation</span>
      <span className="ma-footer-links">
        <a href="https://mathematics.art/legal-notice">Legal Notice</a>
        <a href="https://github.com/Sultanow/polytopes" target="_blank" rel="noreferrer">GitHub ↗</a>
      </span>
    </footer>
  );
}

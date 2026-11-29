const year = new Date().getFullYear();

/** Footer of mathematics.art (start page and Impressum). */
export default function HomeFooter() {
  return (
    <footer className="math-footer math-container">
      <span>© {year} mathematics.art</span>
      <span>Research · Geometry · Visualisation</span>
      <span className="math-footer-links">
        <a href="https://mathematics.art/legal-notice">Legal Notice</a>
        <a href="https://github.com/Sultanow/polytopes" target="_blank" rel="noreferrer">GitHub ↗</a>
      </span>
    </footer>
  );
}

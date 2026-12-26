export default function Home() {
  return (
    <main className="page">
      <p className="eyebrow">RESEARCH EVIDENCE INTELLIGENCE</p>
      <h1>ResearchGraph</h1>
      <p className="intro">
        Explore research findings, compare methodologies, and trace every
        insight back to its source evidence.
      </p>
      <section className="status" aria-labelledby="status-title">
        <h2 id="status-title">Development in progress</h2>
        <p>
          The research workspace is being built. Paper ingestion, hybrid
          retrieval, evidence comparison, and graph exploration will arrive
          incrementally.
        </p>
      </section>
    </main>
  );
}

import AuthPanel from '../components/AuthPanel.jsx'
import { ThemeToggle } from '../components/Common.jsx'

/**
 * Public landing page.
 *
 * Every figure here is copied from evaluation/results/semantic-20261202-095335.md
 * or read off the running system. Nothing is rounded, relabelled or invented,
 * and the sample answer is the verbatim output rather than a cleaned-up one.
 *
 * That matters more than usual for this project: the argument it makes is
 * that retrieval quality was *measured*. A table a reviewer can diff against
 * the repository and find wrong would discredit the measurement too.
 */

const AUTHOR = 'Maryam Habib'
const EVAL_RUN = 'evaluation/results/semantic-20261202-095335.md'

/* -------------------------------------------------------------- hero stats */

const STATS = [
  { value: '0.962', label: 'Precision@1', icon: 'target' },
  { value: '0.981', label: 'Mean reciprocal rank', icon: 'rank' },
  { value: '1.000', label: 'Citations on-document', icon: 'quote' },
  { value: '58', label: 'Graded questions', icon: 'check' },
]

/* ------------------------------------------------------------ the exchange */
/*
 * Captured from the demo workspace. The answer is exactly what the offline
 * extractive generator returns, bullets and preamble included — it quotes
 * retrieved sentences rather than writing prose. The 2026 handbook grants 25
 * days; the 2025 edition in the same corpus grants 22, which is what makes
 * the citation worth checking.
 */
const EXCHANGE = {
  question: 'Under the 2026 handbook, how many days of paid annual leave do employees get?',
  preamble: 'Based on the documents retrieved for this question:',
  bullets: [
    'Annual Leave All permanent employees are entitled to 25 days of paid annual leave per calendar year, in addition to public holidays. [1]',
    '3.1 Carry Over A maximum of 5 unused annual leave days may be carried into the following calendar year. [1]',
  ],
  citation: { document: 'employee-handbook-2026.pdf', page: 'page 1 of 3', score: '1.363' },
  meta: ['strong evidence', 'hybrid · vector + BM25', '8 of 32 chunks', '23ms retrieval'],
}

/* ------------------------------------------------------------------ table */

const COLUMNS = [
  { key: 'p1', label: 'P@1', dir: '↑' },
  { key: 'mrr', label: 'MRR', dir: '↑' },
  { key: 'ndcg', label: 'nDCG@10', dir: '↑' },
  { key: 'correct', label: 'Correct', dir: '↑' },
  { key: 'ms', label: 'p50 retrieval', dir: '↓' },
]

const ARMS = [
  { name: 'Vector only', p1: '0.774', mrr: '0.864', ndcg: '0.879', correct: '0.660', ms: '31ms' },
  {
    name: 'BM25 only',
    p1: '0.906', mrr: '0.947', ndcg: '0.927', correct: '0.717', ms: '3ms',
    tag: { text: 'Fastest', kind: 'live' },
  },
  { name: 'Hybrid (RRF)', p1: '0.849', mrr: '0.925', ndcg: '0.917', correct: '0.717', ms: '33ms' },
  { name: 'Hybrid (weighted)', p1: '0.925', mrr: '0.962', ndcg: '0.937', correct: '0.774', ms: '35ms' },
  {
    name: 'Hybrid + proximity rerank',
    p1: '0.925', mrr: '0.962', ndcg: '0.949', correct: '0.774', ms: '23ms',
    tag: { text: 'Default', kind: 'accent' },
    highlight: true,
  },
  {
    name: 'Hybrid + cross-encoder',
    p1: '0.962', mrr: '0.981', ndcg: '0.964', correct: '0.755', ms: '2289ms',
    tag: { text: 'Best quality', kind: 'live' },
    warn: 'Needs a GPU to be practical',
  },
]

/* --------------------------------------------------------------- features */

const FEATURES = [
  {
    icon: 'doc',
    title: 'Document processing',
    body: 'PDF, DOCX, TXT, MD, CSV',
  },
  {
    icon: 'search',
    title: 'Hybrid retrieval',
    body: 'BM25 + dense vectors, fused',
  },
  {
    icon: 'quote',
    title: 'Answer attribution',
    body: 'Page-level citations with scores',
  },
  {
    icon: 'shield',
    title: 'Tenant isolation',
    body: 'Scoped in SQL, 12 attacking tests',
  },
]

const PIPELINE = [
  { icon: 'extract', title: 'Extract', body: 'Text with page numbers intact' },
  { icon: 'chunk', title: 'Chunk', body: '256-token target, measured' },
  { icon: 'embed', title: 'Embed', body: 'MiniLM, 384 dimensions' },
  { icon: 'search', title: 'Search', body: 'Vectors and BM25 in parallel' },
  { icon: 'rank', title: 'Rerank', body: 'Cross-encoder or proximity' },
  { icon: 'check', title: 'Ground', body: 'Unsupported claims stripped' },
]

/* ----------------------------------------------------------------- bottom */

const LIMITS = [
  'Answers 4 of 5 unanswerable questions — refusal measures 0.200',
  'Pronoun follow-ups lose 0.300 MRR; query rewriting is not implemented',
  'The best reranker is ~100× slower: 2289ms against 23ms',
]

const LOCAL = [
  'No API key needed to run it',
  'SQLite and local files by default',
  'Every fallback is reported, not hidden',
]

const STACK = [
  'FastAPI', 'SQLAlchemy 2', 'React 18', 'sentence-transformers',
  'PyMuPDF', 'python-docx', 'pgvector', 'Tesseract OCR',
]

const SOURCES = [
  { ref: EVAL_RUN, note: 'Every figure in the table above' },
  { ref: 'evaluation/datasets/questions.json', note: '53 answerable, 5 unanswerable' },
  { ref: 'backend/tests/test_isolation.py', note: 'The 12 cross-tenant attempts' },
]

/* ------------------------------------------------------------------ icons */

function Icon({ name, size = 20 }) {
  const paths = {
    target: (<><circle cx="12" cy="12" r="8" /><circle cx="12" cy="12" r="3" /></>),
    rank: (<><path d="M4 18V9" /><path d="M10 18V5" /><path d="M16 18v-6" /><path d="M21 18H3" /></>),
    quote: (<><path d="M4 7h16" /><path d="M4 12h10" /><path d="M4 17h7" /><circle cx="18" cy="16" r="3" /></>),
    check: (<><circle cx="12" cy="12" r="9" /><path d="m8.5 12 2.5 2.5 4.5-5" /></>),
    doc: (<><path d="M13 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9z" /><path d="M13 2v7h7" /></>),
    search: (<><circle cx="11" cy="11" r="7" /><path d="m20 20-3.5-3.5" /></>),
    shield: <path d="M12 3l7 3v6c0 4.4-2.9 8.3-7 9.5C7.9 20.3 5 16.4 5 12V6z" />,
    extract: (<><path d="M12 3v12" /><path d="m8 11 4 4 4-4" /><path d="M4 17v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2" /></>),
    chunk: (<><rect x="3" y="4" width="18" height="5" rx="1.5" /><rect x="3" y="12" width="18" height="2.5" rx="1" /><rect x="3" y="17" width="12" height="2.5" rx="1" /></>),
    embed: (<><circle cx="6" cy="7" r="2.5" /><circle cx="18" cy="7" r="2.5" /><circle cx="12" cy="17" r="2.5" /><path d="M8 8.5 10.5 15M16 8.5 13.5 15M8.5 7h7" /></>),
  }
  return (
    <svg viewBox="0 0 24 24" width={size} height={size} fill="none" stroke="currentColor"
      strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {paths[name]}
    </svg>
  )
}

/** Stacked sheets with a lens: the shape of the product, not a stock image. */
function HeroArt() {
  return (
    <svg className="hero-art" viewBox="0 0 320 250" fill="none" aria-hidden="true">
      <defs>
        <linearGradient id="ha-sheet" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="var(--bg-2)" />
          <stop offset="100%" stopColor="var(--bg-3)" />
        </linearGradient>
        <linearGradient id="ha-badge" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="var(--accent)" />
          <stop offset="100%" stopColor="var(--accent-3)" />
        </linearGradient>
      </defs>

      <rect x="74" y="26" width="128" height="164" rx="12" fill="url(#ha-sheet)"
        stroke="var(--border-hi)" transform="rotate(-8 138 108)" opacity="0.75" />
      <rect x="96" y="34" width="128" height="164" rx="12" fill="url(#ha-sheet)"
        stroke="var(--border-hi)" transform="rotate(5 160 116)" opacity="0.9" />
      <rect x="86" y="44" width="134" height="168" rx="12" fill="var(--bg-2)"
        stroke="var(--border-hi)" />

      {[66, 84, 102, 120, 138, 156].map((y, i) => (
        <rect key={y} x="104" y={y} width={i % 3 === 2 ? 60 : 98} height="6" rx="3"
          fill="var(--accent)" opacity={0.10 + i * 0.025} />
      ))}

      <circle cx="96" cy="150" r="30" fill="var(--bg-2)" stroke="var(--accent)" strokeWidth="2.5" />
      <path d="M117 171l14 14" stroke="var(--accent)" strokeWidth="5" strokeLinecap="round" />
      <path d="M86 150l7 7 13-14" stroke="var(--accent)" strokeWidth="3"
        strokeLinecap="round" strokeLinejoin="round" fill="none" />

      <rect x="214" y="150" width="54" height="54" rx="17" fill="url(#ha-badge)" />
      <path d="M232 177l6 6 12-13" stroke="#fff" strokeWidth="3.4"
        strokeLinecap="round" strokeLinejoin="round" fill="none" />
    </svg>
  )
}

/** Turns [n] in the captured answer into the marker the app itself draws. */
function Marked({ text }) {
  return (
    <>
      {text.split(/(\[\d+\])/).map((part, i) =>
        /^\[\d+\]$/.test(part) ? (
          <span className="marker" key={i}>{part.replace(/[[\]]/g, '')}</span>
        ) : (
          part
        ),
      )}
    </>
  )
}

function Eyebrow({ children }) {
  return (
    <span className="eyebrow">
      <span className="eyebrow__dot" />
      {children}
    </span>
  )
}

/* ------------------------------------------------------------------- page */

export default function Landing({ onSignedIn, theme, onToggleTheme }) {
  return (
    <div className="site" id="top">
      <header className="navbar">
        <div className="navbar__inner">
          <a className="logo" href="#top">
            <span className="logo__mark" aria-hidden="true">DI</span>
            Document Intelligence
          </a>

          <nav className="navpills">
            <a href="#practice">In practice</a>
            <a href="#how">How it works</a>
            <a href="#results">Results</a>
            <a href="#limits">Limits</a>
            <a href="#sources">Sources</a>
          </nav>

          <div className="navbar__spacer" />
          <ThemeToggle theme={theme} onToggle={onToggleTheme} />
          <a className="btn btn--sm navbar__signin" href="#signin">Sign in</a>
          <a className="btn btn--primary btn--sm" href="#signin">Open the live demo →</a>
        </div>
      </header>

      <main>
        {/* ----------------------------------------------------------- hero */}
        <section className="hero">
          <div className="hero__copy">
            <Eyebrow>Retrieval-augmented document intelligence</Eyebrow>

            <h1 className="hero__title">
              Ask your documents a question.{' '}
              <span className="hero__accent">Trace every answer back to the page.</span>
            </h1>

            <p className="hero__lede">
              Upload contracts, handbooks and reports. The platform extracts, chunks and indexes
              them, then answers in natural language — every claim carrying a citation to the
              passage it came from.
            </p>

            <dl className="statbar">
              {STATS.map((stat) => (
                <div className="statcard" key={stat.label}>
                  <span className="statcard__icon"><Icon name={stat.icon} size={17} /></span>
                  <div>
                    <dd className="statcard__value">{stat.value}</dd>
                    <dt className="statcard__label">{stat.label}</dt>
                  </div>
                </div>
              ))}
            </dl>

            <p className="hero__foot">
              Measured over 58 graded questions, hybrid retrieval with cross-encoder reranking.{' '}
              <a className="link" href="#results">Every configuration is tabled below</a>, including
              the ones that lost.
            </p>
          </div>

          <div className="hero__side">
            <HeroArt />
            <div className="hero__auth">
              <AuthPanel onSignedIn={onSignedIn} />
            </div>
          </div>
        </section>

        {/* ------------------------------------------------------ in practice */}
        <section className="band" id="practice">
          <div className="band__inner band__inner--split">
            <div className="band__intro">
              <Eyebrow>In practice</Eyebrow>
              <h2 className="band__title">One question, start to finish</h2>
              <p className="band__lede">
                Captured from the demo workspace this page signs you into — the answer, the
                citation and the timings are what the running system returned.
              </p>
            </div>

            <div className="exchange">
              <div className="bubble bubble--ask">
                <span className="bubble__avatar" aria-hidden="true"><Icon name="doc" size={15} /></span>
                <p>{EXCHANGE.question}</p>
              </div>

              <div className="bubble bubble--answer">
                <span className="bubble__avatar bubble__avatar--ai" aria-hidden="true">
                  <Icon name="search" size={15} />
                </span>
                <div>
                  <p className="bubble__preamble">{EXCHANGE.preamble}</p>
                  <ul className="bubble__list">
                    {EXCHANGE.bullets.map((bullet) => (
                      <li key={bullet}><Marked text={bullet} /></li>
                    ))}
                  </ul>

                  <div className="citechip">
                    <span className="marker">1</span>
                    <span className="citechip__doc">{EXCHANGE.citation.document}</span>
                    <span className="citechip__sep">·</span>
                    <span>{EXCHANGE.citation.page}</span>
                    <span className="citechip__sep">·</span>
                    <span className="mono">score {EXCHANGE.citation.score}</span>
                  </div>

                  <div className="bubble__meta">
                    {EXCHANGE.meta.map((item) => (
                      <span className="tagchip" key={item}>{item}</span>
                    ))}
                  </div>
                </div>
              </div>

              <p className="exchange__note">
                Verbatim output. The offline generator quotes retrieved sentences rather than
                writing prose — the corpus also holds a 2025 edition granting 22 days, which is
                what makes the citation worth checking.
              </p>
            </div>
          </div>
        </section>

        {/* --------------------------------------------------------- features */}
        <section className="band band--tight">
          <div className="band__inner">
            <div className="featurerow">
              {FEATURES.map((feature) => (
                <article className="featurecard" key={feature.title}>
                  <span className="featurecard__icon"><Icon name={feature.icon} size={19} /></span>
                  <div>
                    <h3>{feature.title}</h3>
                    <p>{feature.body}</p>
                  </div>
                </article>
              ))}
            </div>
          </div>
        </section>

        {/* ------------------------------------------------------ the pipeline */}
        <section className="band" id="how">
          <div className="band__inner band__inner--split">
            <div className="band__intro">
              <Eyebrow>How it works</Eyebrow>
              <h2 className="band__title">From upload to a cited answer</h2>
              <p className="band__lede">
                Six stages. Each one is swappable, and the dashboard reports which
                implementation actually loaded.
              </p>
            </div>

            <ol className="flow">
              {PIPELINE.map((stage, index) => (
                <li className="flow__step" key={stage.title}>
                  <span className="flow__icon"><Icon name={stage.icon} size={18} /></span>
                  <h3>{stage.title}</h3>
                  <p>{stage.body}</p>
                  {index < PIPELINE.length - 1 && (
                    <span className="flow__arrow" aria-hidden="true">→</span>
                  )}
                </li>
              ))}
            </ol>
          </div>
        </section>

        {/* ----------------------------------------------------------- results */}
        <section className="band" id="results">
          <div className="band__inner band__inner--split">
            <div className="band__intro">
              <Eyebrow>Measured results</Eyebrow>
              <h2 className="band__title">Six configurations, one evaluation set</h2>
              <p className="band__lede">
                53 answerable and 5 unanswerable questions across lexical, semantic and mixed
                families. Reproduce with <code className="mono">python -m scripts.evaluate</code>.
              </p>
              <p className="band__source mono">{EVAL_RUN}</p>
            </div>

            <div className="resultcard">
              <div className="resultcard__scroll">
                <table className="rtable">
                  <thead>
                    <tr>
                      <th>Configuration</th>
                      {COLUMNS.map((column) => (
                        <th key={column.key}>
                          {column.label} <span className="rtable__dir">{column.dir}</span>
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {ARMS.map((arm) => (
                      <tr key={arm.name} className={arm.highlight ? 'is-default' : ''}>
                        <th scope="row">
                          <span className="rtable__name">{arm.name}</span>
                          {arm.tag && (
                            <span className={`pill pill--${arm.tag.kind}`}>{arm.tag.text}</span>
                          )}
                        </th>
                        {COLUMNS.map((column) => (
                          <td key={column.key} className={column.key === 'ms' ? 'rtable__ms' : ''}>
                            {arm[column.key]}
                            {column.key === 'ms' && arm.warn && (
                              <span className="rtable__warn" title={arm.warn}>▲</span>
                            )}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <p className="resultcard__note">
                Latency is retrieval only and excludes generation. <strong>Correct</strong> is
                graded against reference answers and is capped by the offline extractive
                generator, which is why retrieval and answer quality are reported separately.
                BM25 alone beats dense retrieval on this corpus — that result is why the stack is
                hybrid.
              </p>
            </div>
          </div>
        </section>

        {/* ----------------------------------------------------------- closing */}
        <section className="band band--tight" id="limits">
          <div className="band__inner">
            <div className="quadrants">
              <article className="quadrant" id="sources-anchor">
                <h3 className="quadrant__title">
                  <span className="quadrant__icon quadrant__icon--warn"><Icon name="target" size={15} /></span>
                  What it does not do yet
                </h3>
                <ul className="quadrant__list">
                  {LIMITS.map((item) => <li key={item}>{item}</li>)}
                </ul>
              </article>

              <article className="quadrant">
                <h3 className="quadrant__title">
                  <span className="quadrant__icon"><Icon name="shield" size={15} /></span>
                  Everything runs locally first
                </h3>
                <ul className="quadrant__list">
                  {LOCAL.map((item) => <li key={item}>{item}</li>)}
                </ul>
              </article>

              <article className="quadrant">
                <h3 className="quadrant__title">
                  <span className="quadrant__icon"><Icon name="chunk" size={15} /></span>
                  Built with
                </h3>
                <div className="chipwrap">
                  {STACK.map((item) => <span className="techchip" key={item}>{item}</span>)}
                </div>
              </article>

              <article className="quadrant" id="sources">
                <h3 className="quadrant__title">
                  <span className="quadrant__icon"><Icon name="quote" size={15} /></span>
                  Sources
                </h3>
                <ul className="quadrant__sources">
                  {SOURCES.map((source) => (
                    <li key={source.ref}>
                      <span className="mono">{source.ref}</span>
                      <span className="quadrant__note">{source.note}</span>
                    </li>
                  ))}
                </ul>
              </article>
            </div>
          </div>
        </section>
      </main>

      <div className="ctabar">
        <div className="ctabar__inner">
          <span className="ctabar__text">
            24 sample documents, already indexed. No sign-up.
          </span>
          <a className="btn btn--primary btn--sm" href="#signin">Open the demo →</a>
        </div>
      </div>

      <footer className="footer">
        <div className="footer__inner">
          <span className="footer__brand">Enterprise AI Document Intelligence</span>
          <span className="footer__sep">·</span>
          <span>Built by {AUTHOR}</span>
          <span className="footer__spacer" />
          <span className="footer__note">
            Every figure drawn from the repository’s own evaluation runs
          </span>
        </div>
      </footer>
    </div>
  )
}

import { useEffect, useMemo, useState } from 'react'
import { api } from '../lib/api.js'
import {
  Alert,
  Card,
  Pip,
  formatBytes,
  formatCount,
  timeAgo,
} from '../components/Common.jsx'
import ActivityChart from '../components/ActivityChart.jsx'

/**
 * Workspace dashboard.
 *
 * Every figure here is read from /stats, /stats/activity or the capability
 * report. There is deliberately no "accuracy" tile: nothing in this system
 * grades a live answer, so a number there would be decoration. Retrieval
 * quality is measured properly in the evaluation harness, against a graded
 * question set, and that is where it is reported.
 */

const RANGES = [
  { id: 7, label: '7D' },
  { id: 30, label: '30D' },
  { id: 90, label: '90D' },
]

function Stat({ label, value, hint, tone = '', delta }) {
  return (
    <article className={`stat ${tone ? `stat--${tone}` : ''}`}>
      <header className="stat__head">
        <span className="stat__label">{label}</span>
        {delta}
      </header>
      <div className="stat__value">{value}</div>
      {hint && <div className="stat__hint">{hint}</div>}
    </article>
  )
}

/**
 * Week-over-week change, shown only when the comparison window actually has
 * traffic in it. Growth measured against zero is a division by zero dressed
 * up as a percentage, so that case prints "first activity" instead.
 */
function Delta({ points }) {
  if (!points || points.length < 14) return null
  const recent = points.slice(-7).reduce((sum, p) => sum + p.questions, 0)
  const previous = points.slice(-14, -7).reduce((sum, p) => sum + p.questions, 0)

  if (previous === 0) {
    return recent > 0 ? <span className="delta delta--new">first activity</span> : null
  }
  const change = Math.round(((recent - previous) / previous) * 100)
  if (change === 0) return <span className="delta delta--flat">no change</span>
  return (
    <span className={`delta ${change > 0 ? 'delta--up' : 'delta--down'}`}>
      {change > 0 ? '▲' : '▼'} {Math.abs(change)}%
    </span>
  )
}

function Capability({ label, value, note, pip }) {
  return (
    <div className="cap">
      <div className="cap__head">
        <span className="cap__label">{label}</span>
        {pip && <Pip kind={pip.kind}>{pip.text}</Pip>}
      </div>
      <div className="cap__value">{value}</div>
      <div className="cap__note">{note}</div>
    </div>
  )
}

function Capabilities({ capabilities }) {
  if (!capabilities) return null
  const { embeddings, llm, ocr, reranker } = capabilities
  const hybrid = capabilities.retrieval_strategy === 'hybrid'

  return (
    <Card title="Active AI stack">
      <div className="cap-grid">
        <Capability
          label="Embeddings"
          value={embeddings.model}
          note={`${embeddings.dimension}-dim`}
          pip={
            embeddings.semantic
              ? { kind: 'live', text: 'semantic' }
              : { kind: 'warn', text: 'lexical fallback' }
          }
        />
        <Capability
          label="Language model"
          value={llm.model}
          note={llm.hosted ? `hosted · ${llm.provider}` : 'assembles answers from retrieved text'}
          pip={llm.hosted ? { kind: 'live', text: 'hosted' } : { kind: 'warn', text: 'extractive' }}
        />
        <Capability
          label="Retrieval"
          value={hybrid ? 'Hybrid' : 'Vector only'}
          note={
            hybrid
              ? `vector + BM25 · ${capabilities.fusion_strategy} fusion`
              : 'dense search only'
          }
          pip={hybrid ? { kind: 'live', text: 'hybrid' } : { kind: 'off', text: 'dense' }}
        />
        <Capability
          label="Reranker"
          value={reranker?.model || 'none'}
          note={
            !reranker || reranker.provider === 'none'
              ? 'retrieval order used as-is'
              : reranker.neural
                ? 'trained cross-encoder'
                : 'proximity heuristic'
          }
          pip={
            !reranker || reranker.provider === 'none'
              ? { kind: 'off', text: 'off' }
              : reranker.neural
                ? { kind: 'live', text: 'neural' }
                : { kind: 'live', text: 'heuristic' }
          }
        />
        <Capability
          label="OCR"
          value={ocr.available ? `Tesseract ${ocr.version}` : 'Unavailable'}
          note={ocr.available ? 'scanned pages readable' : ocr.reason}
          pip={ocr.available ? { kind: 'live', text: 'ready' } : { kind: 'off', text: 'off' }}
        />
        <Capability
          label="Storage"
          value={capabilities.vector_store}
          note={`${capabilities.database} · ${capabilities.job_backend} jobs`}
          pip={{ kind: 'live', text: 'ready' }}
        />
      </div>

      {capabilities.warnings?.length > 0 && (
        <div className="stack" style={{ marginTop: 16, gap: 10 }}>
          {capabilities.warnings.map((warning, index) => (
            <Alert key={index} kind="warn">
              {warning}
            </Alert>
          ))}
        </div>
      )}
    </Card>
  )
}

export default function Dashboard({ documents, capabilities }) {
  const [stats, setStats] = useState(null)
  const [activity, setActivity] = useState(null)
  const [conversations, setConversations] = useState([])
  const [range, setRange] = useState(30)
  const [error, setError] = useState('')

  useEffect(() => {
    let cancelled = false
    Promise.all([api.stats(), api.listConversations().catch(() => [])])
      .then(([statsResult, conversationList]) => {
        if (cancelled) return
        setStats(statsResult)
        setConversations(conversationList)
      })
      .catch((err) => !cancelled && setError(err.message))
    return () => {
      cancelled = true
    }
    // Re-fetch when the document set changes, so the metrics track uploads.
  }, [documents.length])

  useEffect(() => {
    let cancelled = false
    api
      .activity(range)
      .then((result) => !cancelled && setActivity(result))
      .catch(() => !cancelled && setActivity(null))
    return () => {
      cancelled = true
    }
  }, [range, documents.length])

  const indexed = useMemo(() => {
    if (!stats || !stats.documents_total) return null
    return Math.round((stats.documents_ready / stats.documents_total) * 100)
  }, [stats])

  return (
    <div className="stack">
      <Alert>{error}</Alert>

      {stats && (
        <div className="stat-grid">
          <Stat
            label="Questions answered"
            value={formatCount(stats.questions_asked)}
            hint={`across ${formatCount(stats.conversations_total)} conversation${
              stats.conversations_total === 1 ? '' : 's'
            }`}
            delta={<Delta points={activity?.points} />}
          />
          <Stat
            label="Documents indexed"
            value={formatCount(stats.documents_ready)}
            hint={
              indexed === null
                ? 'nothing uploaded yet'
                : `${indexed}% of ${formatCount(stats.documents_total)} uploaded`
            }
            tone={stats.documents_ready > 0 ? 'live' : ''}
          />
          <Stat
            label="Searchable chunks"
            value={formatCount(stats.chunks_total)}
            hint={`${formatBytes(stats.storage_bytes)} stored`}
          />
          <Stat
            label="Avg answer time"
            value={stats.questions_asked ? `${stats.avg_answer_ms.toFixed(0)}ms` : '—'}
            hint={
              stats.questions_asked
                ? 'retrieval plus generation'
                : 'no answers measured yet'
            }
            tone="accent"
          />
        </div>
      )}

      {(stats?.documents_processing > 0 || stats?.documents_failed > 0) && (
        <div className="stat-grid stat-grid--secondary">
          {stats.documents_processing > 0 && (
            <Stat
              label="Processing"
              value={formatCount(stats.documents_processing)}
              hint="indexing in the background"
              tone="warn"
            />
          )}
          {stats.documents_failed > 0 && (
            <Stat
              label="Failed"
              value={formatCount(stats.documents_failed)}
              hint="retry them from the Documents tab"
              tone="bad"
            />
          )}
        </div>
      )}

      <div className="dash-row">
        <Card
          title="Questions per day"
          actions={
            <div className="chips chips--sm">
              {RANGES.map((option) => (
                <button
                  key={option.id}
                  className="chip"
                  aria-pressed={range === option.id}
                  onClick={() => setRange(option.id)}
                  type="button"
                >
                  {option.label}
                </button>
              ))}
            </div>
          }
        >
          {activity ? (
            <>
              <ActivityChart points={activity.points} />
              <p className="faint" style={{ margin: '10px 0 0' }}>
                {activity.total_questions === 0
                  ? `No questions in the last ${activity.days} days.`
                  : `${formatCount(activity.total_questions)} question${
                      activity.total_questions === 1 ? '' : 's'
                    } in the last ${activity.days} days${
                      activity.busiest_day ? ` · busiest ${activity.busiest_day}` : ''
                    }.`}
              </p>
            </>
          ) : (
            <p className="muted" style={{ margin: 0 }}>
              Loading…
            </p>
          )}
        </Card>

        <Card title="Recent questions">
          {conversations.length === 0 ? (
            <p className="faint" style={{ margin: 0 }}>
              Nothing asked yet.
            </p>
          ) : (
            <ol className="recent">
              {conversations.slice(0, 6).map((conversation) => (
                <li className="recent__item" key={conversation.id}>
                  <span className="recent__text">{conversation.title}</span>
                  <span className="recent__meta">
                    {conversation.message_count > 0 && (
                      <span className="faint">
                        {conversation.message_count} message
                        {conversation.message_count === 1 ? '' : 's'}
                      </span>
                    )}
                    <span className="faint">{timeAgo(conversation.updated_at)}</span>
                  </span>
                </li>
              ))}
            </ol>
          )}
        </Card>
      </div>

      <Capabilities capabilities={capabilities} />
    </div>
  )
}

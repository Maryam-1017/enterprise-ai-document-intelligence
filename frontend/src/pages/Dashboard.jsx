import { useEffect, useState } from 'react'
import { api } from '../lib/api.js'
import { Alert, Card, formatBytes } from '../components/Common.jsx'

function Metric({ value, label }) {
  return (
    <div className="metric">
      <div className="metric__value">{value}</div>
      <div className="metric__label">{label}</div>
    </div>
  )
}

/**
 * Surfaces the backend's capability report verbatim.
 *
 * The point is that a viewer can tell at a glance whether they are looking at
 * real semantic retrieval and a hosted model, or the offline fallbacks. A demo
 * that hides this is a demo you cannot trust.
 */
function Capabilities({ capabilities }) {
  if (!capabilities) return null
  const { embeddings, llm, ocr, reranker } = capabilities
  return (
    <Card title="Active AI stack">
      <div className="cap-grid">
        <div className="metric">
          <div className="metric__label">Embeddings</div>
          <div style={{ fontWeight: 600, marginTop: 4 }}>{embeddings.model}</div>
          <div className="faint">
            {embeddings.dimension}-dim ·{' '}
            {embeddings.semantic ? 'semantic model' : 'lexical fallback'}
          </div>
        </div>
        <div className="metric">
          <div className="metric__label">Language model</div>
          <div style={{ fontWeight: 600, marginTop: 4 }}>{llm.model}</div>
          <div className="faint">{llm.hosted ? `hosted · ${llm.provider}` : 'offline extractive'}</div>
        </div>
        <div className="metric">
          <div className="metric__label">OCR</div>
          <div style={{ fontWeight: 600, marginTop: 4 }}>
            {ocr.available ? `Tesseract ${ocr.version}` : 'Unavailable'}
          </div>
          <div className="faint">{ocr.available ? 'scanned pages readable' : ocr.reason}</div>
        </div>
        <div className="metric">
          <div className="metric__label">Retrieval</div>
          <div style={{ fontWeight: 600, marginTop: 4 }}>
            {capabilities.retrieval_strategy === 'hybrid' ? 'Hybrid' : 'Vector only'}
          </div>
          <div className="faint">
            {capabilities.retrieval_strategy === 'hybrid'
              ? `vector + BM25, ${capabilities.fusion_strategy} fusion`
              : 'dense search only'}
          </div>
        </div>
        <div className="metric">
          <div className="metric__label">Reranker</div>
          <div style={{ fontWeight: 600, marginTop: 4 }}>
            {reranker?.model || 'none'}
          </div>
          <div className="faint">
            {reranker?.provider === 'none'
              ? 'retrieval order used as-is'
              : reranker?.neural
                ? 'trained cross-encoder'
                : 'proximity heuristic'}
          </div>
        </div>
        <div className="metric">
          <div className="metric__label">Storage</div>
          <div style={{ fontWeight: 600, marginTop: 4 }}>{capabilities.vector_store}</div>
          <div className="faint">
            {capabilities.database} · {capabilities.job_backend} jobs
          </div>
        </div>
      </div>

      {capabilities.warnings?.length > 0 && (
        <div className="stack" style={{ marginTop: 14 }}>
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

export default function Dashboard({ documents }) {
  const [stats, setStats] = useState(null)
  const [capabilities, setCapabilities] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    let cancelled = false
    Promise.all([api.stats(), api.capabilities()])
      .then(([statsResult, capabilitiesResult]) => {
        if (cancelled) return
        setStats(statsResult)
        setCapabilities(capabilitiesResult)
      })
      .catch((err) => !cancelled && setError(err.message))
    return () => {
      cancelled = true
    }
    // Re-fetch when the document set changes, so the metrics track uploads.
  }, [documents.length])

  return (
    <div className="stack">
      <Alert>{error}</Alert>

      <Card title="Workspace">
        {stats ? (
          <div className="metrics">
            <Metric value={stats.documents_total} label="Documents" />
            <Metric value={stats.documents_ready} label="Indexed" />
            <Metric value={stats.documents_processing} label="Processing" />
            <Metric value={stats.documents_failed} label="Failed" />
            <Metric value={stats.chunks_total.toLocaleString()} label="Searchable chunks" />
            <Metric value={stats.questions_asked} label="Questions asked" />
            <Metric value={`${stats.avg_answer_ms.toFixed(0)}ms`} label="Avg answer time" />
            <Metric value={formatBytes(stats.storage_bytes)} label="Storage used" />
          </div>
        ) : (
          <p className="muted">Loading…</p>
        )}
      </Card>

      <Capabilities capabilities={capabilities} />
    </div>
  )
}

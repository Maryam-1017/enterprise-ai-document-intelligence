import { useRef, useState } from 'react'
import { api, openDocument } from '../lib/api.js'
import { Alert, Card, StatusBadge, formatBytes } from '../components/Common.jsx'

const ACCEPT = '.pdf,.docx,.txt,.md,.csv'

export default function Documents({ documents, loading, refresh }) {
  const [error, setError] = useState('')
  const [results, setResults] = useState(null)
  const [uploading, setUploading] = useState(false)
  const [dragOver, setDragOver] = useState(false)
  const [search, setSearch] = useState('')
  const inputRef = useRef(null)

  async function upload(files) {
    if (!files?.length) return
    setUploading(true)
    setError('')
    setResults(null)
    try {
      const response = await api.upload(Array.from(files))
      setResults(response)
      // Processing is asynchronous; App polls while anything is pending.
      refresh()
    } catch (err) {
      setError(err.message)
    } finally {
      setUploading(false)
      if (inputRef.current) inputRef.current.value = ''
    }
  }

  async function remove(document) {
    if (!window.confirm(`Delete "${document.filename}"? This also removes its indexed text.`)) return
    try {
      await api.deleteDocument(document.id)
      refresh()
    } catch (err) {
      setError(err.message)
    }
  }

  async function reprocess(document) {
    try {
      await api.reprocessDocument(document.id)
      refresh()
    } catch (err) {
      setError(err.message)
    }
  }

  const term = search.trim().toLowerCase()
  const visible = term
    ? documents.filter(
        (d) =>
          d.filename.toLowerCase().includes(term) || (d.title || '').toLowerCase().includes(term),
      )
    : documents

  return (
    <div className="stack">
      <Card title="Upload documents">
        <div
          className={`dropzone ${dragOver ? 'dropzone--over' : ''}`}
          onClick={() => inputRef.current?.click()}
          onKeyDown={(e) => e.key === 'Enter' && inputRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault()
            setDragOver(true)
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault()
            setDragOver(false)
            upload(e.dataTransfer.files)
          }}
          role="button"
          tabIndex={0}
        >
          <p style={{ margin: 0, fontWeight: 550 }}>
            {uploading ? 'Uploading…' : 'Drop files here, or click to choose'}
          </p>
          <p className="faint" style={{ margin: '6px 0 0' }}>
            PDF, DOCX, TXT, MD, CSV · up to 25 files at a time
          </p>
          <input
            ref={inputRef}
            type="file"
            multiple
            accept={ACCEPT}
            hidden
            onChange={(e) => upload(e.target.files)}
          />
        </div>

        <Alert>{error}</Alert>

        {results && (
          <div style={{ marginTop: 14 }}>
            <p className="muted" style={{ marginTop: 0 }}>
              {results.accepted} accepted · {results.duplicates} duplicate ·{' '}
              {results.rejected} rejected
            </p>
            {results.results
              .filter((r) => r.status !== 'accepted')
              .map((r, i) => (
                <p key={i} className="faint" style={{ margin: '3px 0' }}>
                  <strong>{r.filename}</strong> — {r.detail}
                </p>
              ))}
          </div>
        )}
      </Card>

      <Card
        title={`Documents (${documents.length})`}
        actions={
          <div className="row">
            <input
              className="input"
              style={{ width: 210 }}
              placeholder="Search…"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
            <button className="btn btn--sm" onClick={refresh} disabled={loading}>
              Refresh
            </button>
          </div>
        }
      >
        {visible.length === 0 ? (
          <div className="empty">
            {loading ? 'Loading…' : documents.length ? 'Nothing matches that search.' : 'No documents yet.'}
          </div>
        ) : (
          <div style={{ overflowX: 'auto' }}>
            <table className="table">
              <thead>
                <tr>
                  <th>Name</th>
                  <th>Status</th>
                  <th>Pages</th>
                  <th>Chunks</th>
                  <th>Size</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {visible.map((document) => (
                  <tr key={document.id}>
                    <td>
                      <div className="table__name">{document.title || document.filename}</div>
                      <div className="faint">
                        {document.filename}
                        {document.used_ocr && ' · OCR'}
                        {document.category && ` · ${document.category}`}
                      </div>
                      {document.error_message && (
                        <div className="faint" style={{ color: 'var(--bad)' }}>
                          {document.error_message}
                        </div>
                      )}
                    </td>
                    <td><StatusBadge status={document.status} /></td>
                    <td>{document.page_count || '—'}</td>
                    <td>{document.chunk_count || '—'}</td>
                    <td>{formatBytes(document.size_bytes)}</td>
                    <td>
                      <div className="row">
                        <button
                          className="btn btn--ghost btn--sm"
                          onClick={() =>
                            openDocument(document.id, document.filename).catch((e) =>
                              setError(e.message),
                            )
                          }
                        >
                          Open
                        </button>
                        {document.status === 'failed' && (
                          <button className="btn btn--ghost btn--sm" onClick={() => reprocess(document)}>
                            Retry
                          </button>
                        )}
                        <button
                          className="btn btn--ghost btn--sm btn--danger"
                          onClick={() => remove(document)}
                        >
                          Delete
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  )
}

import { useMemo, useRef, useState } from 'react'
import { api, openDocument } from '../lib/api.js'
import Tilt from '../components/Tilt.jsx'
import {
  Alert,
  Card,
  StatusBadge,
  formatBytes,
  formatDate,
} from '../components/Common.jsx'
import {
  CloudUploadIcon,
  FileTile,
  OpenIcon,
  RetryIcon,
  SearchIcon,
  TrashIcon,
} from '../components/Icons.jsx'

const ACCEPT = '.pdf,.docx,.txt,.md,.csv'

/** Normalised extension, e.g. ".PDF" and "pdf" both become "pdf". */
function extensionOf(document) {
  const raw = document.extension || document.filename.split('.').pop() || ''
  return raw.replace('.', '').toLowerCase()
}

/**
 * Filter chips, built from the library rather than from a fixed list.
 *
 * The counts are real counts of what is actually here, so a workspace with
 * no spreadsheets simply has no spreadsheet chip, instead of an "XLSX (0)"
 * tab that leads to an empty screen.
 */
function useTypeFilters(documents) {
  return useMemo(() => {
    const counts = new Map()
    for (const document of documents) {
      const ext = extensionOf(document)
      counts.set(ext, (counts.get(ext) || 0) + 1)
    }
    const chips = [...counts.entries()]
      .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
      .map(([ext, count]) => ({ id: ext, label: ext.toUpperCase(), count }))
    return [{ id: 'all', label: 'All', count: documents.length }, ...chips]
  }, [documents])
}

function DocumentCard({ document, onOpen, onDelete, onRetry }) {
  const failed = document.status === 'failed'
  return (
    <Tilt as="article" className={`doc-card ${failed ? 'doc-card--failed' : ''}`} max={5} lift={5}>
      <header className="doc-card__head">
        <FileTile extension={extensionOf(document)} />
        <div className="doc-card__title-group">
          <h3 className="doc-card__title" title={document.title || document.filename}>
            {document.title || document.filename}
          </h3>
          <p className="doc-card__filename" title={document.filename}>
            {document.filename}
          </p>
        </div>
        <StatusBadge status={document.status} />
      </header>

      <dl className="doc-card__facts">
        <div>
          <dt>Size</dt>
          <dd>{formatBytes(document.size_bytes)}</dd>
        </div>
        <div>
          <dt>Pages</dt>
          <dd>{document.page_count || '—'}</dd>
        </div>
        <div>
          <dt>Chunks</dt>
          <dd>{document.chunk_count || '—'}</dd>
        </div>
        <div>
          <dt>Added</dt>
          <dd>{formatDate(document.created_at)}</dd>
        </div>
      </dl>

      {document.used_ocr && <p className="doc-card__flag">Text recovered with OCR</p>}
      {document.error_message && <p className="doc-card__error">{document.error_message}</p>}

      <footer className="doc-card__actions">
        <button className="btn btn--ghost btn--sm" onClick={onOpen} type="button">
          <OpenIcon size={14} />
          Open
        </button>
        {failed && (
          <button className="btn btn--ghost btn--sm" onClick={onRetry} type="button">
            <RetryIcon size={14} />
            Retry
          </button>
        )}
        <div className="grow" />
        <button
          className="icon-btn icon-btn--sm icon-btn--danger"
          onClick={onDelete}
          aria-label={`Delete ${document.filename}`}
          title="Delete"
          type="button"
        >
          <TrashIcon size={15} />
        </button>
      </footer>
    </Tilt>
  )
}

export default function Documents({ documents, loading, refresh, query = '', onQuery }) {
  const [error, setError] = useState('')
  const [results, setResults] = useState(null)
  const [uploading, setUploading] = useState(false)
  const [dragOver, setDragOver] = useState(false)
  const [type, setType] = useState('all')
  const [localSearch, setLocalSearch] = useState('')
  const inputRef = useRef(null)

  // The topbar search and this page's own box drive the same filter; whichever
  // the user last typed into wins, so neither silently overrides the other.
  const search = onQuery ? query : localSearch
  const setSearch = onQuery || setLocalSearch

  const filters = useTypeFilters(documents)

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
    if (!window.confirm(`Delete "${document.filename}"? This also removes its indexed text.`))
      return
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
  const visible = documents.filter((document) => {
    if (type !== 'all' && extensionOf(document) !== type) return false
    if (!term) return true
    return (
      document.filename.toLowerCase().includes(term) ||
      (document.title || '').toLowerCase().includes(term)
    )
  })

  return (
    <div className="stack">
      <section className="card">
        <div className="card__body">
          <div
            className={`dropzone ${dragOver ? 'dropzone--over' : ''} ${uploading ? 'is-busy' : ''}`}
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
            <span className="dropzone__icon">
              <CloudUploadIcon size={30} />
            </span>
            <p className="dropzone__title">
              {uploading ? 'Uploading…' : 'Drop files here, or click to browse'}
            </p>
            <div className="dropzone__types">
              {['PDF', 'DOCX', 'TXT', 'MD', 'CSV'].map((label) => (
                <span className="chip chip--static" key={label}>
                  {label}
                </span>
              ))}
            </div>
            <p className="faint" style={{ margin: '10px 0 0' }}>
              Up to 25 files at a time · indexing runs in the background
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
        </div>
      </section>

      <Card
        title="Your documents"
        actions={
          <div className="row">
            <label className="searchbox searchbox--sm">
              <SearchIcon size={15} />
              <input
                type="search"
                value={search}
                placeholder="Filter by name…"
                onChange={(e) => setSearch(e.target.value)}
                aria-label="Filter documents by name"
              />
            </label>
            <button className="btn btn--sm" onClick={refresh} disabled={loading} type="button">
              Refresh
            </button>
          </div>
        }
      >
        <div className="chips">
          {filters.map((filter) => (
            <button
              key={filter.id}
              className="chip"
              aria-pressed={type === filter.id}
              onClick={() => setType(filter.id)}
              type="button"
            >
              {filter.label}
              <span className="chip__count">{filter.count}</span>
            </button>
          ))}
        </div>

        {visible.length === 0 ? (
          <div className="empty">
            {loading
              ? 'Loading…'
              : documents.length
                ? 'Nothing matches that filter.'
                : 'No documents yet — add some above.'}
          </div>
        ) : (
          <div className="doc-grid">
            {visible.map((document) => (
              <DocumentCard
                key={document.id}
                document={document}
                onOpen={() =>
                  openDocument(document.id, document.filename).catch((e) => setError(e.message))
                }
                onDelete={() => remove(document)}
                onRetry={() => reprocess(document)}
              />
            ))}
          </div>
        )}
      </Card>
    </div>
  )
}

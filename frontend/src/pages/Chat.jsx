import { useCallback, useEffect, useRef, useState } from 'react'
import { api, openDocument } from '../lib/api.js'
import { Alert, Card, formatPages } from '../components/Common.jsx'

/**
 * Renders answer text with [n] turned into clickable citation markers.
 *
 * The backend guarantees every marker in the text corresponds to a retrieved
 * source (app/rag/engine.py strips the ones that do not), but this still
 * checks before linking: a marker without a matching source renders as plain
 * text rather than a control that goes nowhere.
 */
function AnswerText({ text, citations, onCite }) {
  const parts = []
  const pattern = /\[(\d{1,2})\]/g
  let last = 0
  let match

  while ((match = pattern.exec(text)) !== null) {
    if (match.index > last) parts.push(text.slice(last, match.index))
    const marker = Number(match[1])
    const citation = citations.find((c) => c.marker === marker)
    parts.push(
      citation ? (
        <button
          key={`${match.index}-${marker}`}
          className="cite-marker"
          onClick={() => onCite(marker)}
          title={`${citation.document_title} — ${formatPages(citation.page_start, citation.page_end)}`}
        >
          {marker}
        </button>
      ) : (
        match[0]
      ),
    )
    last = pattern.lastIndex
  }
  if (last < text.length) parts.push(text.slice(last))

  return <div className="msg__body">{parts}</div>
}

function Sources({ citations, activeMarker, onOpen }) {
  if (!citations?.length) return null
  return (
    <div className="sources">
      <div className="sources__title">
        {citations.length} source{citations.length > 1 ? 's' : ''}
      </div>
      {citations.map((citation) => (
        <div
          key={citation.marker}
          className={`source ${activeMarker === citation.marker ? 'source--active' : ''}`}
          id={`source-${citation.marker}`}
        >
          <span className="source__num">{citation.marker}</span>
          <div className="grow">
            <div className="row wrap">
              <span className="source__doc">{citation.document_title}</span>
              <span className="faint">{formatPages(citation.page_start, citation.page_end)}</span>
              <span className="faint mono">score {citation.score.toFixed(3)}</span>
              <button
                className="btn btn--ghost btn--sm"
                onClick={() => onOpen(citation.document_id, citation.document_title)}
              >
                Open
              </button>
            </div>
            <div className="source__snippet">{citation.snippet}</div>
          </div>
        </div>
      ))}
    </div>
  )
}

function Meta({ meta }) {
  if (!meta) return null
  const evidenceColor = { strong: 'var(--good)', moderate: 'var(--warn)', weak: 'var(--warn)', none: 'var(--text-faint)' }
  return (
    <div className="meta-row">
      <span style={{ color: evidenceColor[meta.evidence] }}>evidence: {meta.evidence}</span>
      {!meta.grounded && <span style={{ color: 'var(--bad)' }}>ungrounded claims removed</span>}
      <span>{meta.chunks_retrieved} of {meta.candidates_considered} chunks used</span>
      <span>
        {meta.strategy === 'hybrid' ? 'hybrid (vector + BM25)' : 'vector'}
        {meta.reranker && meta.reranker !== 'none' ? ` + ${meta.reranker}` : ''}
      </span>
      <span>{meta.retrieval_ms}ms retrieval · {meta.generation_ms}ms generation</span>
      <span className="mono">{meta.provider}/{meta.model}</span>
    </div>
  )
}

const SUGGESTIONS = [
  'What is the annual leave entitlement?',
  'What is the notice period after probation?',
  'What are the penalties for early termination?',
]

export default function Chat({ documents }) {
  const [conversations, setConversations] = useState([])
  const [conversationId, setConversationId] = useState(null)
  const [messages, setMessages] = useState([])
  const [question, setQuestion] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [activeMarker, setActiveMarker] = useState(null)
  const [scope, setScope] = useState('')
  const endRef = useRef(null)

  const readyDocuments = documents.filter((d) => d.status === 'ready')

  const loadConversations = useCallback(async () => {
    try {
      setConversations(await api.listConversations())
    } catch {
      // A failed sidebar load must not block asking a question.
    }
  }, [])

  useEffect(() => {
    loadConversations()
  }, [loadConversations])

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [messages])

  async function openConversation(id) {
    setError('')
    try {
      const detail = await api.getConversation(id)
      setConversationId(id)
      setMessages(detail.messages)
    } catch (err) {
      setError(err.message)
    }
  }

  async function removeConversation(id, event) {
    event.stopPropagation()
    try {
      await api.deleteConversation(id)
      if (id === conversationId) {
        setConversationId(null)
        setMessages([])
      }
      loadConversations()
    } catch (err) {
      setError(err.message)
    }
  }

  function startNew() {
    setConversationId(null)
    setMessages([])
    setError('')
  }

  async function submit(event, preset) {
    event?.preventDefault()
    const text = (preset ?? question).trim()
    if (!text || busy) return

    setBusy(true)
    setError('')
    setQuestion('')
    // Show the question immediately; the answer replaces the placeholder.
    setMessages((current) => [...current, { id: `local-${Date.now()}`, role: 'user', content: text }])

    try {
      const payload = { question: text }
      if (conversationId) payload.conversation_id = conversationId
      if (scope) payload.document_ids = [scope]

      const response = await api.ask(payload)
      setConversationId(response.conversation_id)
      setMessages((current) => [
        ...current,
        {
          id: response.message_id,
          role: 'assistant',
          content: response.answer,
          citations: response.citations,
          meta: response.meta,
        },
      ])
      loadConversations()
    } catch (err) {
      setError(err.message)
      // Drop the optimistic question so the thread does not show an unanswered turn.
      setMessages((current) => current.slice(0, -1))
      setQuestion(text)
    } finally {
      setBusy(false)
    }
  }

  function jumpToSource(marker) {
    setActiveMarker(marker)
    document.getElementById(`source-${marker}`)?.scrollIntoView({ behavior: 'smooth', block: 'center' })
  }

  return (
    <div className="chat">
      <Card
        title="Conversations"
        className="conversations"
        actions={
          <button className="btn btn--ghost btn--sm" onClick={startNew}>
            New
          </button>
        }
      >
        {conversations.length === 0 && <p className="faint">No conversations yet.</p>}
        {conversations.map((conversation) => (
          <div
            key={conversation.id}
            className="conversation"
            aria-current={conversation.id === conversationId}
            onClick={() => openConversation(conversation.id)}
            onKeyDown={(e) => e.key === 'Enter' && openConversation(conversation.id)}
            role="button"
            tabIndex={0}
          >
            <span className="conversation__title">{conversation.title}</span>
            <button
              className="btn btn--ghost btn--sm"
              onClick={(e) => removeConversation(conversation.id, e)}
              aria-label="Delete conversation"
            >
              ×
            </button>
          </div>
        ))}
      </Card>

      <Card title="Ask your documents">
        {readyDocuments.length === 0 && (
          <Alert kind="warn">
            No documents are indexed yet. Upload some in the Documents tab — answers can only
            come from documents in this workspace.
          </Alert>
        )}

        <div className="thread">
          {messages.length === 0 && readyDocuments.length > 0 && (
            <div className="empty">
              <p>Ask a question about your {readyDocuments.length} indexed document(s).</p>
              <div className="row wrap" style={{ justifyContent: 'center', marginTop: 10 }}>
                {SUGGESTIONS.map((suggestion) => (
                  <button
                    key={suggestion}
                    className="btn btn--sm"
                    onClick={(e) => submit(e, suggestion)}
                  >
                    {suggestion}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((message) => (
            <div key={message.id} className={`msg msg--${message.role}`}>
              <div className="msg__role">{message.role === 'user' ? 'You' : 'Assistant'}</div>
              {message.role === 'assistant' ? (
                <>
                  <AnswerText
                    text={message.content}
                    citations={message.citations || []}
                    onCite={jumpToSource}
                  />
                  <Sources
                    citations={message.citations}
                    activeMarker={activeMarker}
                    onOpen={(id, title) => openDocument(id, title).catch((e) => setError(e.message))}
                  />
                  <Meta meta={message.meta} />
                </>
              ) : (
                <div className="msg__body">{message.content}</div>
              )}
            </div>
          ))}

          {busy && (
            <div className="msg">
              <div className="msg__role">Assistant</div>
              <div className="muted row">
                <span className="dot dot--spin" /> Searching documents…
              </div>
            </div>
          )}
          <div ref={endRef} />
        </div>

        <Alert>{error}</Alert>

        <form className="composer" onSubmit={submit}>
          <textarea
            className="textarea grow"
            rows={2}
            placeholder="Ask a question about your documents…"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) submit(e)
            }}
            disabled={busy}
          />
          <button className="btn btn--primary" type="submit" disabled={busy || !question.trim()}>
            Ask
          </button>
        </form>

        {readyDocuments.length > 1 && (
          <div className="row" style={{ marginTop: 10 }}>
            <label className="faint" htmlFor="scope">
              Limit to
            </label>
            <select
              id="scope"
              className="select"
              style={{ maxWidth: 320 }}
              value={scope}
              onChange={(e) => setScope(e.target.value)}
            >
              <option value="">All documents</option>
              {readyDocuments.map((document) => (
                <option key={document.id} value={document.id}>
                  {document.title || document.filename}
                </option>
              ))}
            </select>
          </div>
        )}
      </Card>
    </div>
  )
}

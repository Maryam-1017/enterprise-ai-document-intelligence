import { useCallback, useEffect, useRef, useState } from 'react'
import { api, openDocument } from '../lib/api.js'
import { Alert, Card, formatPages, timeAgo } from '../components/Common.jsx'
import {
  ChatIcon,
  PaperclipIcon,
  PlusIcon,
  SendIcon,
  TrashIcon,
  WelcomeArt,
} from '../components/Icons.jsx'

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
  const tone = {
    strong: 'live',
    moderate: 'warn',
    weak: 'warn',
    none: 'off',
  }[meta.evidence]

  return (
    <div className="meta-row">
      <span className={`meta-chip meta-chip--${tone}`}>
        <span className="dot" />
        {meta.evidence} evidence
      </span>
      {!meta.grounded && (
        <span className="meta-chip meta-chip--bad">ungrounded claims removed</span>
      )}
      <span className="meta-chip">
        {meta.strategy === 'hybrid' ? 'hybrid · vector + BM25' : 'vector'}
        {meta.reranker && meta.reranker !== 'none' ? ` → ${meta.reranker}` : ''}
      </span>
      <span className="meta-chip">
        {meta.chunks_retrieved}/{meta.candidates_considered} chunks
      </span>
      <span className="meta-chip">
        {meta.retrieval_ms}ms retrieval · {meta.generation_ms}ms generation
      </span>
      <span className="meta-chip mono">{meta.model}</span>
    </div>
  )
}

const SUGGESTIONS = [
  'What is the annual leave entitlement?',
  'What is the notice period after probation?',
  'What are the penalties for early termination?',
]

export default function Chat({ documents, capabilities, refresh }) {
  const [conversations, setConversations] = useState([])
  const [conversationId, setConversationId] = useState(null)
  const [messages, setMessages] = useState([])
  const [question, setQuestion] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [activeMarker, setActiveMarker] = useState(null)
  const [scope, setScope] = useState('')
  const endRef = useRef(null)
  const fileRef = useRef(null)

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

  /**
   * The paperclip uploads into the same library the Documents tab manages.
   * Indexing is asynchronous, so this says the file is not answerable yet
   * instead of implying the next question can already use it.
   */
  async function attach(files) {
    if (!files?.length) return
    setError('')
    setNotice('')
    try {
      const response = await api.upload(Array.from(files))
      const names = Array.from(files)
        .map((file) => file.name)
        .join(', ')
      setNotice(
        response.accepted > 0
          ? `Indexing ${names}. It becomes searchable once processing finishes.`
          : `Nothing was added: ${response.results.map((r) => r.detail).join('; ')}`,
      )
      refresh?.()
    } catch (err) {
      setError(err.message)
    } finally {
      if (fileRef.current) fileRef.current.value = ''
    }
  }

  async function submit(event, preset) {
    event?.preventDefault()
    const text = (preset ?? question).trim()
    if (!text || busy) return

    setBusy(true)
    setError('')
    setNotice('')
    setQuestion('')
    // Show the question immediately; the answer replaces the placeholder.
    setMessages((current) => [
      ...current,
      { id: `local-${Date.now()}`, role: 'user', content: text },
    ])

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
    document
      .getElementById(`source-${marker}`)
      ?.scrollIntoView({ behavior: 'smooth', block: 'center' })
  }

  const extractive = capabilities && !capabilities.llm?.hosted

  return (
    <div className="chat">
      <Card
        title="Conversations"
        className="conversations"
        actions={
          <button className="btn btn--sm" onClick={startNew} type="button">
            <PlusIcon size={14} />
            New
          </button>
        }
      >
        {conversations.length === 0 && (
          <p className="faint" style={{ margin: 0 }}>
            No conversations yet.
          </p>
        )}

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
            <span className="conversation__icon" aria-hidden="true">
              <ChatIcon size={15} />
            </span>
            <span className="conversation__text">
              <span className="conversation__head">
                <span className="conversation__title">{conversation.title}</span>
                <span className="conversation__time">{timeAgo(conversation.updated_at)}</span>
              </span>
              {conversation.preview && (
                <span className="conversation__preview">{conversation.preview}</span>
              )}
            </span>
            <button
              className="icon-btn icon-btn--sm conversation__delete"
              onClick={(e) => removeConversation(conversation.id, e)}
              aria-label={`Delete ${conversation.title}`}
              type="button"
            >
              <TrashIcon size={14} />
            </button>
          </div>
        ))}
      </Card>

      <section className="card chat__main">
        <div className="card__body chat__body">
          {readyDocuments.length === 0 && (
            <Alert kind="warn">
              No documents are indexed yet. Upload some in the Documents tab — answers can
              only come from documents in this workspace.
            </Alert>
          )}

          <div className="thread">
            {messages.length === 0 && readyDocuments.length > 0 && (
              <div className="welcome">
                <WelcomeArt />
                <h2 className="welcome__title">
                  Welcome to <span className="welcome__accent">Document Intelligence</span>
                </h2>
                <p className="welcome__lede">
                  Ask a question about your {readyDocuments.length} indexed document
                  {readyDocuments.length === 1 ? '' : 's'}. Every answer cites the passage it
                  came from.
                </p>
                <div className="suggestions">
                  {SUGGESTIONS.map((suggestion) => (
                    <button
                      key={suggestion}
                      className="suggestion"
                      onClick={(e) => submit(e, suggestion)}
                      type="button"
                    >
                      {suggestion}
                      <span className="suggestion__arrow">→</span>
                    </button>
                  ))}
                </div>
                {extractive && (
                  <p className="welcome__note">
                    Running the offline extractive model: answers are assembled from retrieved
                    passages verbatim and cannot summarise across documents.
                  </p>
                )}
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
                      onOpen={(id, title) =>
                        openDocument(id, title).catch((e) => setError(e.message))
                      }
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
          {notice && <Alert kind="warn">{notice}</Alert>}

          <form className="composer" onSubmit={submit}>
            <button
              className="composer__attach"
              onClick={() => fileRef.current?.click()}
              aria-label="Attach a document"
              title="Attach a document"
              type="button"
            >
              <PaperclipIcon size={17} />
            </button>
            <input
              ref={fileRef}
              type="file"
              multiple
              accept=".pdf,.docx,.txt,.md,.csv"
              hidden
              onChange={(e) => attach(e.target.files)}
            />
            <textarea
              className="composer__input"
              rows={1}
              placeholder="Ask a question about your documents…"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) submit(e)
              }}
              disabled={busy}
            />
            <button
              className="btn btn--primary composer__send"
              type="submit"
              disabled={busy || !question.trim()}
            >
              <SendIcon size={15} />
              Ask
            </button>
          </form>

          <div className="composer__foot">
            <span className="faint">Enter to send · Shift+Enter for a new line</span>
            {readyDocuments.length > 1 && (
              <label className="composer__scope">
                <span className="faint">Limit to</span>
                <select
                  className="select select--sm"
                  value={scope}
                  onChange={(e) => setScope(e.target.value)}
                  aria-label="Limit the question to one document"
                >
                  <option value="">All documents</option>
                  {readyDocuments.map((document) => (
                    <option key={document.id} value={document.id}>
                      {document.title || document.filename}
                    </option>
                  ))}
                </select>
              </label>
            )}
          </div>
        </div>
      </section>
    </div>
  )
}

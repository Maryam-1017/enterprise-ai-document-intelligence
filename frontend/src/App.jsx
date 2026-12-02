import { useCallback, useEffect, useRef, useState } from 'react'
import { api, getToken, setToken } from './lib/api.js'
import Login from './pages/Login.jsx'
import Chat from './pages/Chat.jsx'
import Documents from './pages/Documents.jsx'
import Dashboard from './pages/Dashboard.jsx'

const TABS = [
  { id: 'chat', label: 'Chat' },
  { id: 'documents', label: 'Documents' },
  { id: 'dashboard', label: 'Dashboard' },
]

// Indexing is asynchronous, so the document list is polled while anything is
// still pending. Polling stops as soon as everything settles.
const POLL_MS = 2000

export default function App() {
  const [user, setUser] = useState(null)
  const [booting, setBooting] = useState(true)
  const [tab, setTab] = useState('chat')
  const [documents, setDocuments] = useState([])
  const [loadingDocuments, setLoadingDocuments] = useState(false)
  const pollRef = useRef(null)

  // Restore a session from a stored token.
  useEffect(() => {
    if (!getToken()) {
      setBooting(false)
      return
    }
    api
      .me()
      .then(setUser)
      .catch(() => setToken(null))
      .finally(() => setBooting(false))
  }, [])

  const refreshDocuments = useCallback(async () => {
    setLoadingDocuments(true)
    try {
      const response = await api.listDocuments({ limit: 200 })
      setDocuments(response.items)
      return response.items
    } catch {
      return []
    } finally {
      setLoadingDocuments(false)
    }
  }, [])

  useEffect(() => {
    if (!user) return
    refreshDocuments()
  }, [user, refreshDocuments])

  // Poll only while something is actually processing.
  useEffect(() => {
    if (!user) return undefined
    const busy = documents.some((d) => d.status === 'pending' || d.status === 'processing')
    if (!busy) {
      clearTimeout(pollRef.current)
      return undefined
    }
    pollRef.current = setTimeout(refreshDocuments, POLL_MS)
    return () => clearTimeout(pollRef.current)
  }, [user, documents, refreshDocuments])

  function signOut() {
    setToken(null)
    setUser(null)
    setDocuments([])
    setTab('chat')
  }

  if (booting) {
    return (
      <div className="auth">
        <p className="muted">Loading…</p>
      </div>
    )
  }

  if (!user) return <Login onSignedIn={setUser} />

  const processing = documents.filter(
    (d) => d.status === 'pending' || d.status === 'processing',
  ).length

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="brand__mark" />
          Document Intelligence
        </div>

        <nav className="tabs" role="tablist">
          {TABS.map((item) => (
            <button
              key={item.id}
              className="tab"
              role="tab"
              aria-selected={tab === item.id}
              onClick={() => setTab(item.id)}
            >
              {item.label}
              {item.id === 'documents' && processing > 0 && (
                <span className="badge badge--processing" style={{ marginLeft: 7 }}>
                  <span className="dot dot--spin" />
                  {processing}
                </span>
              )}
            </button>
          ))}
        </nav>

        <div className="topbar__spacer" />
        <span className="topbar__user">{user.email}</span>
        <button className="btn btn--ghost btn--sm" onClick={signOut}>
          Sign out
        </button>
      </header>

      <main className="main">
        {tab === 'chat' && <Chat documents={documents} />}
        {tab === 'documents' && (
          <Documents
            documents={documents}
            loading={loadingDocuments}
            refresh={refreshDocuments}
          />
        )}
        {tab === 'dashboard' && <Dashboard documents={documents} />}
      </main>
    </div>
  )
}

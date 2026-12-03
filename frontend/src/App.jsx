import { useCallback, useEffect, useRef, useState } from 'react'
import { api, getToken, setToken } from './lib/api.js'
import { useTheme } from './components/Common.jsx'
import Sidebar from './components/Sidebar.jsx'
import Topbar from './components/Topbar.jsx'
import Landing from './pages/Landing.jsx'
import Chat from './pages/Chat.jsx'
import Documents from './pages/Documents.jsx'
import Dashboard from './pages/Dashboard.jsx'
import Settings from './pages/Settings.jsx'

const PAGES = {
  chat: { title: 'Chat', subtitle: 'Ask questions across your indexed documents' },
  documents: { title: 'Documents', subtitle: 'Upload, inspect and manage your library' },
  dashboard: { title: 'Dashboard', subtitle: 'Usage, library health and the live AI stack' },
  settings: { title: 'Settings', subtitle: 'Appearance, account and workspace' },
}

// Indexing is asynchronous, so the document list is polled while anything is
// still pending. Polling stops as soon as everything settles.
const POLL_MS = 2000

export default function App() {
  const { theme, preference, setPreference, toggle } = useTheme()
  const [user, setUser] = useState(null)
  const [booting, setBooting] = useState(true)
  const [tab, setTab] = useState('chat')
  const [documents, setDocuments] = useState([])
  const [loadingDocuments, setLoadingDocuments] = useState(false)
  const [capabilities, setCapabilities] = useState(null)
  const [query, setQuery] = useState('')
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
    // Capabilities are fetched once per session and shared: the sidebar, the
    // dashboard and the chat footer read the same report rather than asking
    // three times for an answer that cannot change while the process is up.
    api
      .capabilities()
      .then(setCapabilities)
      .catch(() => setCapabilities(null))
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

  // Stable identity: Topbar registers a window keydown listener keyed on this,
  // and an inline arrow would re-register it on every keystroke.
  const focusSearch = useCallback(() => setTab('documents'), [])

  function signOut() {
    setToken(null)
    setUser(null)
    setDocuments([])
    setCapabilities(null)
    setQuery('')
    setTab('chat')
  }

  if (booting) {
    return (
      <div className="boot">
        <span className="dot dot--spin" />
        <p className="muted">Loading…</p>
      </div>
    )
  }

  if (!user) {
    return <Landing onSignedIn={setUser} theme={theme} onToggleTheme={toggle} />
  }

  const processing = documents.filter(
    (d) => d.status === 'pending' || d.status === 'processing',
  ).length
  const page = PAGES[tab]

  return (
    <div className="app">
      <Sidebar
        tab={tab}
        onTab={setTab}
        user={user}
        processing={processing}
        capabilities={capabilities}
        onSignOut={signOut}
      />

      <div className="workspace">
        <Topbar
          title={page.title}
          subtitle={page.subtitle}
          query={query}
          onQuery={setQuery}
          onFocusSearch={focusSearch}
          theme={theme}
          onToggleTheme={toggle}
        />

        <main className="main">
          {tab === 'chat' && (
            <Chat
              documents={documents}
              capabilities={capabilities}
              refresh={refreshDocuments}
            />
          )}
          {tab === 'documents' && (
            <Documents
              documents={documents}
              loading={loadingDocuments}
              refresh={refreshDocuments}
              query={query}
              onQuery={setQuery}
            />
          )}
          {tab === 'dashboard' && <Dashboard documents={documents} capabilities={capabilities} />}
          {tab === 'settings' && (
            <Settings
              user={user}
              preference={preference}
              onPreference={setPreference}
              capabilities={capabilities}
              onSignOut={signOut}
            />
          )}
        </main>
      </div>
    </div>
  )
}

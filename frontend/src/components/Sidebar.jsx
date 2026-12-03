import { ChatIcon, DashboardIcon, DocumentsIcon, SettingsIcon } from './Icons.jsx'

/**
 * Primary navigation.
 *
 * The slot above the user card holds a live capability summary rather than
 * the upsell a product would put there. There is no paid tier to sell, and
 * inventing one would be the single most dishonest pixel in the interface -
 * whereas "are my answers coming from the real semantic stack right now" is
 * a question a visitor genuinely has, and it is one keystroke from the
 * detail on the dashboard.
 */

const NAV = [
  { id: 'chat', label: 'Chat', Icon: ChatIcon },
  { id: 'documents', label: 'Documents', Icon: DocumentsIcon },
  { id: 'dashboard', label: 'Dashboard', Icon: DashboardIcon },
  { id: 'settings', label: 'Settings', Icon: SettingsIcon },
]

function initials(user) {
  const source = (user.full_name || user.email || '?').trim()
  const parts = source.split(/[\s@._-]+/).filter(Boolean)
  const letters = parts.length > 1 ? parts[0][0] + parts[1][0] : source.slice(0, 2)
  return letters.toUpperCase()
}

function StackCard({ capabilities, onOpen }) {
  if (!capabilities) return null
  const semantic = capabilities.embeddings?.semantic
  const hosted = capabilities.llm?.hosted

  return (
    <button className="stack-card" onClick={onOpen} type="button">
      <span className="stack-card__title">AI stack</span>
      <span className={`stack-card__row ${semantic ? 'is-live' : 'is-warn'}`}>
        <span className="dot" />
        {semantic ? 'Semantic embeddings' : 'Lexical fallback'}
      </span>
      <span className={`stack-card__row ${hosted ? 'is-live' : 'is-warn'}`}>
        <span className="dot" />
        {hosted ? 'Hosted model' : 'Extractive answers'}
      </span>
      <span className="stack-card__link">View details →</span>
    </button>
  )
}

export default function Sidebar({ tab, onTab, user, processing, capabilities, onSignOut }) {
  return (
    <aside className="sidebar">
      <div className="sidebar__brand">
        <span className="brand__mark" aria-hidden="true">
          DI
        </span>
        <span className="sidebar__brand-text">
          Document
          <br />
          Intelligence
        </span>
      </div>

      <nav className="sidebar__nav" aria-label="Sections">
        {NAV.map(({ id, label, Icon }) => (
          <button
            key={id}
            className="nav-item"
            aria-current={tab === id ? 'page' : undefined}
            onClick={() => onTab(id)}
            type="button"
          >
            <Icon size={17} />
            <span className="nav-item__label">{label}</span>
            {id === 'documents' && processing > 0 && (
              <span className="nav-item__badge">
                <span className="dot dot--spin" />
                {processing}
              </span>
            )}
          </button>
        ))}
      </nav>

      <div className="sidebar__spacer" />

      <StackCard capabilities={capabilities} onOpen={() => onTab('dashboard')} />

      <div className="user-card">
        <span className="avatar" aria-hidden="true">
          {initials(user)}
        </span>
        <span className="user-card__text">
          <span className="user-card__name">{user.full_name || 'Signed in'}</span>
          <span className="user-card__email">{user.email}</span>
        </span>
        <button
          className="icon-btn icon-btn--sm"
          onClick={onSignOut}
          aria-label="Sign out"
          title="Sign out"
          type="button"
        >
          <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor"
            strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d="M9 21H6a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h3" />
            <path d="m16 17 5-5-5-5" />
            <path d="M21 12H9" />
          </svg>
        </button>
      </div>
    </aside>
  )
}

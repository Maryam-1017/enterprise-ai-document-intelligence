import { useEffect, useState } from 'react'

export function Card({ title, actions, children, className = '' }) {
  return (
    <section className={`card ${className}`}>
      {(title || actions) && (
        <header className="card__head">
          {title && <h2 className="card__title">{title}</h2>}
          <div className="topbar__spacer" />
          {actions}
        </header>
      )}
      <div className="card__body">{children}</div>
    </section>
  )
}

export function Alert({ kind = 'error', children }) {
  if (!children) return null
  return (
    <div className={`alert alert--${kind}`} role={kind === 'error' ? 'alert' : 'status'}>
      {children}
    </div>
  )
}

const SPINNING = new Set(['pending', 'processing'])

export function StatusBadge({ status }) {
  return (
    <span className={`badge badge--${status}`}>
      <span className={`dot ${SPINNING.has(status) ? 'dot--spin' : ''}`} />
      {status}
    </span>
  )
}

/** Live / fallback / off, legible at a glance without reading the text. */
export function Pip({ kind, children }) {
  return (
    <span className={`pip pip--${kind}`}>
      <span className="dot" />
      {children}
    </span>
  )
}

export function formatBytes(bytes) {
  if (!bytes) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB']
  const exponent = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1)
  const value = bytes / 1024 ** exponent
  return `${value.toFixed(exponent === 0 ? 0 : 1)} ${units[exponent]}`
}

export function formatPages(start, end) {
  if (!start) return ''
  return start === end ? `page ${start}` : `pages ${start}-${end}`
}

export function formatCount(value) {
  return typeof value === 'number' ? value.toLocaleString() : value
}

/* -------------------------------------------------------------- timestamps */

/**
 * Backend timestamps arrive without an offset on SQLite - the column is
 * tz-aware, but SQLite does not store the zone - and they are UTC.
 * JavaScript parses an offsetless ISO date-time as *local* time, so without
 * this every relative time would be wrong by the viewer's UTC offset.
 */
function parseUtc(value) {
  if (!value) return null
  const text = String(value)
  const normalized = /(?:Z|[+-]\d{2}:?\d{2})$/.test(text) ? text : `${text}Z`
  const parsed = new Date(normalized)
  return Number.isNaN(parsed.getTime()) ? null : parsed
}

export function timeAgo(value) {
  const then = parseUtc(value)
  if (!then) return ''
  const seconds = Math.max(0, (Date.now() - then.getTime()) / 1000)
  if (seconds < 45) return 'just now'
  if (seconds < 3600) return `${Math.round(seconds / 60)}m ago`
  if (seconds < 86400) return `${Math.round(seconds / 3600)}h ago`
  if (seconds < 604800) return `${Math.round(seconds / 86400)}d ago`
  return then.toLocaleDateString(undefined, { month: 'short', day: 'numeric' })
}

export function formatDate(value) {
  const parsed = parseUtc(value)
  return parsed
    ? parsed.toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' })
    : ''
}

/* ------------------------------------------------------------------ theme */

const THEME_KEY = 'docintel.theme'
const PREFERENCES = new Set(['auto', 'light', 'dark'])

function readStoredPreference() {
  try {
    const stored = localStorage.getItem(THEME_KEY)
    return PREFERENCES.has(stored) ? stored : 'auto'
  } catch {
    return 'auto'
  }
}

function systemTheme() {
  return window.matchMedia?.('(prefers-color-scheme: light)').matches ? 'light' : 'dark'
}

/**
 * Three states: `auto` follows the OS and keeps following it, `light` and
 * `dark` pin the choice.
 *
 * What is stored is the preference, not the resolved value - so someone on
 * auto whose machine switches to dark at sunset actually gets dark, instead
 * of being frozen at whatever it was on their first visit.
 */
export function useTheme() {
  const [preference, setPreference] = useState(readStoredPreference)
  const [system, setSystem] = useState(systemTheme)

  useEffect(() => {
    const query = window.matchMedia?.('(prefers-color-scheme: light)')
    if (!query) return undefined
    const onChange = () => setSystem(query.matches ? 'light' : 'dark')
    query.addEventListener('change', onChange)
    return () => query.removeEventListener('change', onChange)
  }, [])

  const theme = preference === 'auto' ? system : preference

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme)
    try {
      localStorage.setItem(THEME_KEY, preference)
    } catch {
      // Non-fatal: the choice simply will not survive a reload.
    }
  }, [theme, preference])

  return {
    theme,
    preference,
    setPreference,
    toggle: () => setPreference(theme === 'dark' ? 'light' : 'dark'),
  }
}

export function ThemeToggle({ theme, onToggle }) {
  return (
    <button
      className="icon-btn"
      onClick={onToggle}
      aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
      title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
    >
      {theme === 'dark' ? <SunIcon /> : <MoonIcon />}
    </button>
  )
}

/* ------------------------------------------------------------------ icons */

const ICON = {
  width: 16,
  height: 16,
  viewBox: '0 0 24 24',
  fill: 'none',
  stroke: 'currentColor',
  strokeWidth: 1.8,
  strokeLinecap: 'round',
  strokeLinejoin: 'round',
  'aria-hidden': true,
}

export function SunIcon() {
  return (
    <svg {...ICON}>
      <circle cx="12" cy="12" r="4" />
      <path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" />
    </svg>
  )
}

export function MoonIcon() {
  return (
    <svg {...ICON}>
      <path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z" />
    </svg>
  )
}

export function SparkIcon() {
  return (
    <svg {...ICON} width="13" height="13">
      <path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z" />
    </svg>
  )
}

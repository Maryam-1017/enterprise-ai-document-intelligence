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

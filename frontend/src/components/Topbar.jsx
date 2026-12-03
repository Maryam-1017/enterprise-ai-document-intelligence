import { useEffect, useRef } from 'react'
import { SearchIcon } from './Icons.jsx'
import { ThemeToggle } from './Common.jsx'

/**
 * The search box filters the document library and is wired to ⌘K / Ctrl-K.
 *
 * It searches documents only, and says so in its placeholder. A box labelled
 * "search anything" that quietly searches one thing is worse than a smaller
 * promise kept - and questions about document *contents* already have a
 * better home one tab over, in chat.
 */
export default function Topbar({ title, subtitle, query, onQuery, onFocusSearch, theme, onToggleTheme }) {
  const inputRef = useRef(null)

  useEffect(() => {
    function onKeyDown(event) {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault()
        onFocusSearch?.()
        inputRef.current?.focus()
        inputRef.current?.select()
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [onFocusSearch])

  return (
    <header className="topbar">
      <div className="topbar__heading">
        <h1 className="topbar__title">{title}</h1>
        {subtitle && <p className="topbar__subtitle">{subtitle}</p>}
      </div>

      <div className="topbar__spacer" />

      <label className="searchbox">
        <SearchIcon size={16} />
        <input
          ref={inputRef}
          type="search"
          value={query}
          placeholder="Search documents…"
          onChange={(event) => {
            onQuery(event.target.value)
            if (event.target.value) onFocusSearch?.()
          }}
          aria-label="Search documents"
        />
        <kbd className="kbd">⌘K</kbd>
      </label>

      <ThemeToggle theme={theme} onToggle={onToggleTheme} />
    </header>
  )
}

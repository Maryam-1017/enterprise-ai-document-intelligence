/**
 * Inline SVG icons.
 *
 * Inline rather than an icon package: the set is small, every glyph here is
 * actually used, and shipping a font or a 300-icon library to draw nine
 * shapes is a bad trade. They inherit `currentColor` and size from the
 * `size` prop so they tint with whatever they sit in.
 */

function Svg({ size = 18, children, ...rest }) {
  return (
    <svg
      viewBox="0 0 24 24"
      width={size}
      height={size}
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      {...rest}
    >
      {children}
    </svg>
  )
}

export const ChatIcon = (p) => (
  <Svg {...p}>
    <path d="M20 14a2 2 0 0 1-2 2H8l-4 3V6a2 2 0 0 1 2-2h12a2 2 0 0 1 2 2z" />
  </Svg>
)

export const DocumentsIcon = (p) => (
  <Svg {...p}>
    <path d="M13 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V9z" />
    <path d="M13 3v6h6" />
  </Svg>
)

export const DashboardIcon = (p) => (
  <Svg {...p}>
    <path d="M6 20v-6" />
    <path d="M12 20V7" />
    <path d="M18 20v-9" />
  </Svg>
)

export const SettingsIcon = (p) => (
  <Svg {...p}>
    <circle cx="12" cy="12" r="3" />
    <path d="M19.4 14a1.6 1.6 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.6 1.6 0 0 0-1.8-.3 1.6 1.6 0 0 0-1 1.5V20a2 2 0 1 1-4 0v-.1A1.6 1.6 0 0 0 9 18.4a1.6 1.6 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.6 1.6 0 0 0 .3-1.8 1.6 1.6 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1A1.6 1.6 0 0 0 4.6 9a1.6 1.6 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.6 1.6 0 0 0 1.8.3H9a1.6 1.6 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.6 1.6 0 0 0 1 1.5 1.6 1.6 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.6 1.6 0 0 0-.3 1.8V9a1.6 1.6 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.6 1.6 0 0 0-1.5 1z" />
  </Svg>
)

export const SearchIcon = (p) => (
  <Svg {...p}>
    <circle cx="11" cy="11" r="7" />
    <path d="m20 20-3.5-3.5" />
  </Svg>
)

export const SendIcon = (p) => (
  <Svg {...p}>
    <path d="M21 3 10.5 13.5" />
    <path d="M21 3l-6.8 18-3.7-7.5L3 9.8z" />
  </Svg>
)

export const PaperclipIcon = (p) => (
  <Svg {...p}>
    <path d="M20.4 11.6 12 20a5 5 0 0 1-7-7l8.5-8.5a3.3 3.3 0 1 1 4.7 4.7L9.6 17.7a1.7 1.7 0 1 1-2.3-2.3l7.8-7.8" />
  </Svg>
)

export const SignOutIcon = (p) => (
  <Svg {...p}>
    <path d="M9 21H6a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h3" />
    <path d="m16 17 5-5-5-5" />
    <path d="M21 12H9" />
  </Svg>
)

export const PlusIcon = (p) => (
  <Svg {...p}>
    <path d="M12 5v14" />
    <path d="M5 12h14" />
  </Svg>
)

export const TrashIcon = (p) => (
  <Svg {...p}>
    <path d="M4 7h16" />
    <path d="M10 11v6" />
    <path d="M14 11v6" />
    <path d="M5 7l1 13a2 2 0 0 0 2 2h8a2 2 0 0 0 2-2l1-13" />
    <path d="M9 7V4h6v3" />
  </Svg>
)

export const RetryIcon = (p) => (
  <Svg {...p}>
    <path d="M21 12a9 9 0 1 1-2.6-6.4" />
    <path d="M21 4v5h-5" />
  </Svg>
)

export const OpenIcon = (p) => (
  <Svg {...p}>
    <path d="M14 4h6v6" />
    <path d="M20 4 11 13" />
    <path d="M18 14v5a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h5" />
  </Svg>
)

export const CheckIcon = (p) => (
  <Svg {...p}>
    <path d="m4 12.5 5 5L20 6.5" />
  </Svg>
)

export const CloudUploadIcon = (p) => (
  <Svg {...p}>
    <path d="M7 18a4.5 4.5 0 0 1-.6-9A6 6 0 0 1 18 8.4 4 4 0 0 1 17.5 18" />
    <path d="M12 12v8" />
    <path d="m9 15 3-3 3 3" />
  </Svg>
)

/**
 * The empty-chat illustration: a document with a retrieval spark orbiting it.
 * Drawn here rather than shipped as a raster so it re-tints with the theme
 * and stays crisp at any density.
 */
export function WelcomeArt() {
  return (
    <svg
      className="welcome-art"
      viewBox="0 0 220 170"
      width="220"
      height="170"
      fill="none"
      aria-hidden="true"
    >
      <defs>
        <linearGradient id="wa-page" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="var(--accent)" stopOpacity="0.20" />
          <stop offset="100%" stopColor="var(--accent-2)" stopOpacity="0.10" />
        </linearGradient>
        <linearGradient id="wa-badge" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="var(--accent-hi)" />
          <stop offset="100%" stopColor="var(--accent)" />
        </linearGradient>
      </defs>

      {/* orbit */}
      <ellipse
        cx="110"
        cy="86"
        rx="86"
        ry="44"
        stroke="var(--border-hi)"
        strokeWidth="1.2"
        strokeDasharray="4 7"
        transform="rotate(-12 110 86)"
      />

      {/* back page */}
      <rect x="72" y="24" width="78" height="100" rx="10" fill="url(#wa-page)"
        stroke="var(--border-hi)" strokeWidth="1.3" transform="rotate(-7 111 74)" />

      {/* front page */}
      <rect x="80" y="32" width="78" height="100" rx="10" fill="var(--bg-2)"
        stroke="var(--border-hi)" strokeWidth="1.3" />
      {[50, 64, 78, 92, 106].map((y, i) => (
        <rect
          key={y}
          x="93"
          y={y}
          width={i % 2 === 0 ? 52 : 38}
          height="6"
          rx="3"
          fill="var(--accent)"
          opacity={0.14 + i * 0.03}
        />
      ))}

      {/* retrieval badge */}
      <rect x="138" y="88" width="46" height="46" rx="14" fill="url(#wa-badge)" />
      <path
        d="M161 99.5l2.6 6.4 6.4 2.6-6.4 2.6-2.6 6.4-2.6-6.4-6.4-2.6 6.4-2.6z"
        fill="#fff"
      />

      {/* sparks */}
      <path d="M48 56l1.7 4.3 4.3 1.7-4.3 1.7L48 68l-1.7-4.3L42 62l4.3-1.7z"
        fill="var(--accent-3)" opacity="0.75" />
      <path d="M176 44l1.3 3.2 3.2 1.3-3.2 1.3-1.3 3.2-1.3-3.2-3.2-1.3 3.2-1.3z"
        fill="var(--accent-2)" opacity="0.8" />
      <circle cx="56" cy="112" r="4" fill="var(--accent-2)" opacity="0.5" />
    </svg>
  )
}

/** Colour-coded file-type tile, keyed off the real extension. */
const TYPE_TONE = {
  pdf: 'pdf',
  docx: 'doc',
  doc: 'doc',
  txt: 'txt',
  md: 'txt',
  csv: 'sheet',
  xlsx: 'sheet',
}

export function FileTile({ extension, size = 'md' }) {
  const ext = (extension || '').replace('.', '').toLowerCase()
  const tone = TYPE_TONE[ext] || 'other'
  return (
    <span className={`file-tile file-tile--${tone} file-tile--${size}`} aria-hidden="true">
      {ext.slice(0, 4).toUpperCase() || 'FILE'}
    </span>
  )
}

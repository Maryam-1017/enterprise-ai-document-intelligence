import { useMemo, useState } from 'react'

/**
 * Daily question volume: one series, so no legend — the card title names it.
 *
 * The series is whatever /stats/activity returned, zeros included. A quiet
 * workspace draws a flat line along the baseline, which is the truth; it is
 * not smoothed, back-filled or rescaled to look busier than it is.
 */

const W = 720
const H = 180
const PAD = { top: 16, right: 16, bottom: 26, left: 34 }

function niceMax(value) {
  if (value <= 4) return 4
  const magnitude = 10 ** Math.floor(Math.log10(value))
  for (const step of [1, 2, 2.5, 5, 10]) {
    const candidate = step * magnitude
    if (candidate >= value) return candidate
  }
  return 10 * magnitude
}

function shortDate(iso) {
  const [, month, day] = iso.split('-')
  return `${day}/${month}`
}

export default function ActivityChart({ points }) {
  const [hover, setHover] = useState(null)
  const [showTable, setShowTable] = useState(false)

  const geometry = useMemo(() => {
    const data = points || []
    const max = niceMax(Math.max(1, ...data.map((p) => p.questions)))
    const plotW = W - PAD.left - PAD.right
    const plotH = H - PAD.top - PAD.bottom
    const stepX = data.length > 1 ? plotW / (data.length - 1) : 0
    const x = (i) => PAD.left + i * stepX
    const y = (v) => PAD.top + plotH - (v / max) * plotH

    const line = data.map((p, i) => `${i === 0 ? 'M' : 'L'}${x(i)} ${y(p.questions)}`).join(' ')
    const area = data.length
      ? `${line} L${x(data.length - 1)} ${y(0)} L${x(0)} ${y(0)} Z`
      : ''

    return { data, max, x, y, line, area, plotH, stepX }
  }, [points])

  const { data, max, x, y, line, area } = geometry
  if (!data.length) return null

  const ticks = [0, max / 2, max]
  const active = hover === null ? null : data[hover]

  return (
    <div className="chart">
      <div
        className="chart__plot"
        onMouseLeave={() => setHover(null)}
        role="img"
        aria-label={`Questions per day over ${data.length} days, peaking at ${max}`}
      >
        <svg viewBox={`0 0 ${W} ${H}`} className="chart__svg" preserveAspectRatio="xMidYMid meet">
          <defs>
            <linearGradient id="activity-fill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="var(--accent)" stopOpacity="0.30" />
              <stop offset="100%" stopColor="var(--accent)" stopOpacity="0.02" />
            </linearGradient>
          </defs>

          {/* recessive gridlines and value ticks */}
          {ticks.map((tick) => (
            <g key={tick}>
              <line
                x1={PAD.left}
                x2={W - PAD.right}
                y1={y(tick)}
                y2={y(tick)}
                stroke="var(--border)"
                strokeWidth="1"
              />
              <text x={PAD.left - 8} y={y(tick) + 4} className="chart__tick" textAnchor="end">
                {Math.round(tick)}
              </text>
            </g>
          ))}

          <path d={area} fill="url(#activity-fill)" />
          <path
            d={line}
            fill="none"
            stroke="var(--accent)"
            strokeWidth="2"
            strokeLinejoin="round"
            strokeLinecap="round"
          />

          {/* crosshair + marker for the hovered day */}
          {active && (
            <g>
              <line
                x1={x(hover)}
                x2={x(hover)}
                y1={PAD.top}
                y2={H - PAD.bottom}
                stroke="var(--border-hi)"
                strokeWidth="1"
                strokeDasharray="3 3"
              />
              <circle
                cx={x(hover)}
                cy={y(active.questions)}
                r="5"
                fill="var(--accent)"
                stroke="var(--bg-2)"
                strokeWidth="2"
              />
            </g>
          )}

          {/* date labels: ends and middle only, so they never collide */}
          {[0, Math.floor(data.length / 2), data.length - 1]
            .filter((i, index, all) => all.indexOf(i) === index && data[i])
            .map((i) => (
              <text
                key={i}
                x={x(i)}
                y={H - 8}
                className="chart__tick"
                textAnchor={i === 0 ? 'start' : i === data.length - 1 ? 'end' : 'middle'}
              >
                {shortDate(data[i].date)}
              </text>
            ))}

          {/* hit targets, wider than the marks they select */}
          {data.map((point, i) => (
            <rect
              key={point.date}
              x={x(i) - (W - PAD.left - PAD.right) / Math.max(1, (data.length - 1) * 2)}
              y={PAD.top}
              width={(W - PAD.left - PAD.right) / Math.max(1, data.length - 1)}
              height={H - PAD.top - PAD.bottom}
              fill="transparent"
              onMouseEnter={() => setHover(i)}
            />
          ))}
        </svg>

        {active && (
          <div
            className="chart__tooltip"
            style={{ left: `${(x(hover) / W) * 100}%` }}
            role="status"
          >
            <span className="chart__tooltip-date">{active.date}</span>
            <span className="chart__tooltip-value">
              {active.questions} question{active.questions === 1 ? '' : 's'}
            </span>
            {active.questions > 0 && (
              <span className="chart__tooltip-meta">{active.avg_ms}ms average</span>
            )}
          </div>
        )}
      </div>

      <button
        className="btn btn--ghost btn--sm chart__table-toggle"
        onClick={() => setShowTable((open) => !open)}
        aria-expanded={showTable}
        type="button"
      >
        {showTable ? 'Hide data' : 'Show data'}
      </button>

      {showTable && (
        <div className="chart__table">
          <table className="table">
            <thead>
              <tr>
                <th>Date</th>
                <th>Questions</th>
                <th>Avg response</th>
              </tr>
            </thead>
            <tbody>
              {data
                .filter((point) => point.questions > 0)
                .reverse()
                .map((point) => (
                  <tr key={point.date}>
                    <td>{point.date}</td>
                    <td>{point.questions}</td>
                    <td>{point.avg_ms}ms</td>
                  </tr>
                ))}
              {data.every((point) => point.questions === 0) && (
                <tr>
                  <td colSpan={3} className="faint">
                    No questions in this window.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}

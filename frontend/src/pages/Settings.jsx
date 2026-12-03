import { useState } from 'react'
import { Alert, Card, Pip, formatDate } from '../components/Common.jsx'
import { CheckIcon } from '../components/Icons.jsx'

/**
 * Settings.
 *
 * Only settings that are actually wired to something appear here. A theme
 * switch that themes, an account panel reading the real session, and the
 * capability report. Language pickers and notification toggles were left
 * out rather than rendered as controls that change nothing - a switch that
 * does not switch anything is a lie with a nice animation.
 */

const THEMES = [
  { id: 'light', label: 'Light' },
  { id: 'dark', label: 'Dark' },
  { id: 'auto', label: 'Auto' },
]

function Row({ label, children }) {
  return (
    <div className="setting-row">
      <span className="setting-row__label">{label}</span>
      <span className="setting-row__value">{children}</span>
    </div>
  )
}

export default function Settings({ user, preference, onPreference, capabilities, onSignOut }) {
  const [copied, setCopied] = useState(false)

  async function copyWorkspaceId() {
    try {
      await navigator.clipboard.writeText(user.organization_id)
      setCopied(true)
      setTimeout(() => setCopied(false), 1600)
    } catch {
      // Clipboard access can be denied; the id is selectable on screen anyway.
    }
  }

  return (
    <div className="stack">
      <Card title="Appearance">
        <Row label="Theme">
          <div className="seg seg--inline" role="radiogroup" aria-label="Theme">
            {THEMES.map((option) => (
              <button
                key={option.id}
                className="seg__btn"
                role="radio"
                aria-checked={preference === option.id}
                aria-selected={preference === option.id}
                onClick={() => onPreference(option.id)}
                type="button"
              >
                {option.label}
              </button>
            ))}
          </div>
        </Row>
        <p className="faint" style={{ margin: '4px 0 0' }}>
          Auto follows your operating system and keeps following it — including when it
          switches at sunset.
        </p>
      </Card>

      <Card title="Account">
        <Row label="Name">{user.full_name || <span className="faint">Not set</span>}</Row>
        <Row label="Email">{user.email}</Row>
        <Row label="Role">
          <span className="badge badge--ready">
            <span className="dot" />
            {user.role}
          </span>
        </Row>
        <Row label="Workspace ID">
          <button className="copy-field mono" onClick={copyWorkspaceId} type="button" title="Copy">
            {user.organization_id}
            {copied && (
              <span className="copy-field__ok">
                <CheckIcon size={13} /> copied
              </span>
            )}
          </button>
        </Row>
        <Row label="Member since">{formatDate(user.created_at)}</Row>

        <div style={{ marginTop: 18 }}>
          <button className="btn btn--danger" onClick={onSignOut} type="button">
            Sign out
          </button>
        </div>
      </Card>

      <Card title="Workspace isolation">
        <p className="muted" style={{ marginTop: 0 }}>
          Every query is scoped to this workspace in SQL before any ranking happens, so
          documents from another organization are never candidates — not filtered out of
          results, never retrieved at all.
        </p>
        <p className="faint" style={{ margin: 0 }}>
          There is no cross-workspace sharing, and no way to widen the scope from this
          interface. That is deliberate.
        </p>
      </Card>

      {capabilities && (
        <Card title="Active AI stack">
          <Row label="Embeddings">
            <span className="setting-row__stack">
              <span className="mono">{capabilities.embeddings.model}</span>
              <Pip kind={capabilities.embeddings.semantic ? 'live' : 'warn'}>
                {capabilities.embeddings.semantic ? 'semantic' : 'lexical fallback'}
              </Pip>
            </span>
          </Row>
          <Row label="Language model">
            <span className="setting-row__stack">
              <span className="mono">{capabilities.llm.model}</span>
              <Pip kind={capabilities.llm.hosted ? 'live' : 'warn'}>
                {capabilities.llm.hosted ? 'hosted' : 'extractive'}
              </Pip>
            </span>
          </Row>
          <Row label="Retrieval">
            <span className="setting-row__stack">
              <span className="mono">
                {capabilities.retrieval_strategy}
                {capabilities.fusion_strategy ? ` · ${capabilities.fusion_strategy}` : ''}
              </span>
            </span>
          </Row>
          <Row label="Reranker">
            <span className="setting-row__stack">
              <span className="mono">{capabilities.reranker?.model || 'none'}</span>
              {capabilities.reranker?.neural && <Pip kind="live">neural</Pip>}
            </span>
          </Row>
          <Row label="Storage">
            <span className="mono">
              {capabilities.vector_store} · {capabilities.database}
            </span>
          </Row>

          {capabilities.warnings?.length > 0 && (
            <div className="stack" style={{ marginTop: 16, gap: 10 }}>
              {capabilities.warnings.map((warning, index) => (
                <Alert key={index} kind="warn">
                  {warning}
                </Alert>
              ))}
            </div>
          )}
        </Card>
      )}
    </div>
  )
}

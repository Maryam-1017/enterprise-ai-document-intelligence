import { useState } from 'react'
import { api, setToken } from '../lib/api.js'
import { Alert, SparkIcon } from './Common.jsx'

/**
 * Sign-in / registration panel.
 *
 * Lives inside the landing hero rather than on a page of its own: a visitor
 * arriving at a portfolio project should be able to read what the thing does
 * and get into it without a navigation step in between.
 *
 * The demo credentials are deliberately printed. A demo nobody can open is a
 * screenshot, and the workspace behind them holds nothing but generated
 * sample documents.
 */
const DEMO = { email: 'demo@northwind.example.com', password: 'demo-password-2026' }

export default function AuthPanel({ onSignedIn }) {
  const [mode, setMode] = useState('login')
  const [form, setForm] = useState({
    email: '',
    password: '',
    full_name: '',
    organization_name: '',
  })
  const [error, setError] = useState('')
  const [busy, setBusy] = useState('')

  const isRegister = mode === 'register'
  const update = (field) => (event) => setForm({ ...form, [field]: event.target.value })

  function enter(response) {
    setToken(response.access_token)
    onSignedIn(response.user)
  }

  async function submit(event) {
    event.preventDefault()
    setBusy('form')
    setError('')
    try {
      enter(
        isRegister
          ? await api.register(form)
          : await api.login({ email: form.email, password: form.password }),
      )
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy('')
    }
  }

  async function enterDemo() {
    setBusy('demo')
    setError('')
    try {
      enter(await api.login(DEMO))
    } catch (err) {
      setError(
        err.status === 401
          ? 'The demo workspace has not been seeded on this server yet.'
          : err.message,
      )
    } finally {
      setBusy('')
    }
  }

  return (
    <div className="panel auth-panel" id="signin">
      <button
        className="btn btn--primary demo-btn"
        onClick={enterDemo}
        disabled={Boolean(busy)}
        type="button"
      >
        <SparkIcon />
        {busy === 'demo' ? 'Opening demo…' : 'Open the live demo'}
      </button>

      <p className="demo-note">
        24 sample documents, already indexed · no sign-up
        <span className="demo-creds mono">{DEMO.email} / {DEMO.password}</span>
      </p>

      <div className="rule"><span>or use your own workspace</span></div>

      <div className="seg" role="tablist" aria-label="Account">
        <button
          className="seg__btn"
          role="tab"
          aria-selected={!isRegister}
          onClick={() => { setMode('login'); setError('') }}
          type="button"
        >
          Sign in
        </button>
        <button
          className="seg__btn"
          role="tab"
          aria-selected={isRegister}
          onClick={() => { setMode('register'); setError('') }}
          type="button"
        >
          Create workspace
        </button>
      </div>

      <form onSubmit={submit}>
        {isRegister && (
          <>
            <div className="field">
              <label htmlFor="full_name">Your name</label>
              <input
                id="full_name"
                className="input"
                value={form.full_name}
                onChange={update('full_name')}
                autoComplete="name"
              />
            </div>
            <div className="field">
              <label htmlFor="organization_name">Organization</label>
              <input
                id="organization_name"
                className="input"
                placeholder="Acme Legal"
                value={form.organization_name}
                onChange={update('organization_name')}
                autoComplete="organization"
              />
            </div>
          </>
        )}

        <div className="field">
          <label htmlFor="email">Email</label>
          <input
            id="email"
            className="input"
            type="email"
            required
            placeholder="you@company.com"
            value={form.email}
            onChange={update('email')}
            autoComplete="email"
          />
        </div>

        <div className="field">
          <label htmlFor="password">Password</label>
          <input
            id="password"
            className="input"
            type="password"
            required
            minLength={isRegister ? 10 : 1}
            placeholder={isRegister ? 'At least 10 characters' : '••••••••'}
            value={form.password}
            onChange={update('password')}
            autoComplete={isRegister ? 'new-password' : 'current-password'}
          />
          {isRegister && (
            <span className="faint">
              At least 10 characters, mixing letters with numbers or symbols.
            </span>
          )}
        </div>

        <Alert>{error}</Alert>

        <button
          className="btn auth-submit"
          type="submit"
          disabled={Boolean(busy)}
        >
          {busy === 'form' ? 'Please wait…' : isRegister ? 'Create workspace' : 'Sign in'}
        </button>
      </form>

      <p className="auth__note">
        Every workspace is isolated. Documents are only ever searchable by the
        organization that uploaded them — enforced in SQL before anything is scored.
      </p>
    </div>
  )
}

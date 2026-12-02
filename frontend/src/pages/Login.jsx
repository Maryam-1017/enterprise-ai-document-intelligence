import { useState } from 'react'
import { api, setToken } from '../lib/api.js'
import { Alert, Card } from '../components/Common.jsx'

export default function Login({ onSignedIn }) {
  const [mode, setMode] = useState('login')
  const [form, setForm] = useState({
    email: '',
    password: '',
    full_name: '',
    organization_name: '',
  })
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  const isRegister = mode === 'register'
  const update = (field) => (event) => setForm({ ...form, [field]: event.target.value })

  async function submit(event) {
    event.preventDefault()
    setBusy(true)
    setError('')
    try {
      const response = isRegister
        ? await api.register(form)
        : await api.login({ email: form.email, password: form.password })
      setToken(response.access_token)
      onSignedIn(response.user)
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="auth">
      <div className="auth__card">
        <div className="brand" style={{ justifyContent: 'center', marginBottom: 18, fontSize: 18 }}>
          <span className="brand__mark" />
          Document Intelligence
        </div>

        <Card title={isRegister ? 'Create a workspace' : 'Sign in'}>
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
              className="btn btn--primary"
              type="submit"
              disabled={busy}
              style={{ width: '100%', justifyContent: 'center', marginTop: 6 }}
            >
              {busy ? 'Please wait…' : isRegister ? 'Create workspace' : 'Sign in'}
            </button>
          </form>

          <p className="auth__switch muted">
            {isRegister ? 'Already have an account? ' : 'No account yet? '}
            <button
              className="link"
              onClick={() => {
                setMode(isRegister ? 'login' : 'register')
                setError('')
              }}
            >
              {isRegister ? 'Sign in' : 'Create one'}
            </button>
          </p>
        </Card>

        <p className="faint" style={{ textAlign: 'center', marginTop: 14 }}>
          Each workspace is isolated. Documents are only ever searchable by the
          organization that uploaded them.
        </p>
      </div>
    </div>
  )
}

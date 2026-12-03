/**
 * API client.
 *
 * The token lives in memory and in localStorage. localStorage is readable by
 * any script on the origin, so it is the wrong place for a token in a real
 * deployment - the production answer is an httpOnly, SameSite cookie issued by
 * the backend. Noted here rather than hidden; see docs/architecture.md.
 */

const BASE = '/api/v1'
const TOKEN_KEY = 'docintel.token'

let token = null
try {
  token = localStorage.getItem(TOKEN_KEY)
} catch {
  // Private browsing or blocked storage: run without persistence.
}

export function getToken() {
  return token
}

export function setToken(value) {
  token = value
  try {
    if (value) localStorage.setItem(TOKEN_KEY, value)
    else localStorage.removeItem(TOKEN_KEY)
  } catch {
    // Non-fatal: the session simply will not survive a reload.
  }
}

export class ApiError extends Error {
  constructor(message, status, body) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.body = body
  }
}

async function request(path, { method = 'GET', body, isForm = false, signal } = {}) {
  const headers = {}
  if (token) headers.Authorization = `Bearer ${token}`
  if (body && !isForm) headers['Content-Type'] = 'application/json'

  let response
  try {
    response = await fetch(`${BASE}${path}`, {
      method,
      headers,
      body: isForm ? body : body ? JSON.stringify(body) : undefined,
      signal,
    })
  } catch (cause) {
    if (cause.name === 'AbortError') throw cause
    throw new ApiError('Cannot reach the server. Is the backend running?', 0, null)
  }

  if (response.status === 204) return null

  const text = await response.text()
  let payload = null
  if (text) {
    try {
      payload = JSON.parse(text)
    } catch {
      payload = { detail: text }
    }
  }

  if (!response.ok) {
    if (response.status === 401) setToken(null)
    throw new ApiError(describeError(payload, response.status), response.status, payload)
  }
  return payload
}

function describeError(payload, status) {
  const detail = payload?.detail
  if (typeof detail === 'string') return detail
  // FastAPI validation errors arrive as a list of {loc, msg}.
  if (Array.isArray(detail)) {
    return detail
      .map((item) => {
        const field = Array.isArray(item.loc) ? item.loc[item.loc.length - 1] : ''
        return field ? `${field}: ${item.msg}` : item.msg
      })
      .join('; ')
  }
  return `Request failed (${status}).`
}

export const api = {
  register: (data) => request('/auth/register', { method: 'POST', body: data }),
  login: (data) => request('/auth/login', { method: 'POST', body: data }),
  me: () => request('/auth/me'),
  capabilities: () => request('/health/capabilities'),
  stats: () => request('/stats'),
  activity: (days = 30) => request('/stats/activity?days=' + days),

  listDocuments: (params = {}) => {
    const query = new URLSearchParams(
      Object.entries(params).filter(([, v]) => v !== '' && v != null),
    ).toString()
    return request(`/documents${query ? `?${query}` : ''}`)
  },
  documentStatus: (id) => request(`/documents/${id}/status`),
  deleteDocument: (id) => request(`/documents/${id}`, { method: 'DELETE' }),
  reprocessDocument: (id) => request(`/documents/${id}/reprocess`, { method: 'POST' }),
  documentFileUrl: (id) => `${BASE}/documents/${id}/file`,

  upload: (files, category = '') => {
    const form = new FormData()
    for (const file of files) form.append('files', file)
    const query = category ? `?category=${encodeURIComponent(category)}` : ''
    return request(`/documents/upload${query}`, { method: 'POST', body: form, isForm: true })
  },

  ask: (payload, signal) => request('/chat/ask', { method: 'POST', body: payload, signal }),
  listConversations: () => request('/chat/conversations'),
  getConversation: (id) => request(`/chat/conversations/${id}`),
  deleteConversation: (id) => request(`/chat/conversations/${id}`, { method: 'DELETE' }),
}

/**
 * Downloading a document needs the Authorization header, so an <a href> will
 * not do - it would hit the endpoint unauthenticated. Fetch it, then hand the
 * browser a blob URL.
 */
export async function openDocument(id, filename) {
  const response = await fetch(api.documentFileUrl(id), {
    headers: token ? { Authorization: `Bearer ${token}` } : {},
  })
  if (!response.ok) throw new ApiError('Could not open the document.', response.status, null)
  const blob = await response.blob()
  const url = URL.createObjectURL(blob)
  const win = window.open(url, '_blank')
  if (!win) {
    const link = document.createElement('a')
    link.href = url
    link.download = filename || 'document'
    link.click()
  }
  setTimeout(() => URL.revokeObjectURL(url), 60_000)
}

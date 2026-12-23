const BASE = (import.meta.env?.VITE_API_BASE_URL || '').replace(/\/$/, '')

async function request(path, { method = 'GET', body } = {}) {
  let response
  try {
    response = await fetch(`${BASE}/api${path}`, {
      method,
      headers: body ? { 'Content-Type': 'application/json' } : undefined,
      body: body ? JSON.stringify(body) : undefined,
    })
  } catch {
    throw new Error('Cannot reach the AgentGate API. Check that FastAPI is running.')
  }
  const data = await response.json().catch(() => null)
  if (!response.ok) {
    const message = typeof data?.detail === 'string'
      ? data.detail
      : `Request failed (HTTP ${response.status}).`
    const error = new Error(message)
    error.status = response.status
    throw error
  }
  if (!data) throw new Error('The API returned an invalid response.')
  return data
}

export const api = {
  health: () => request('/health'),
  overview: () => request('/overview'),
  audit: () => request('/audit?limit=200'),
  create: architecture => request('/sessions', { method: 'POST', body: { architecture } }),
  session: id => request(`/sessions/${id}`),
  send: (id, prompt) => request(`/sessions/${id}/messages`, {
    method: 'POST', body: { prompt },
  }),
  approve: (id, approvalId, decision) => request(`/sessions/${id}/approval`, {
    method: 'POST', body: { approval_id: approvalId, decision },
  }),
}

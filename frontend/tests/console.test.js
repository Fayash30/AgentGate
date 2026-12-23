import { test } from 'node:test'
import assert from 'node:assert/strict'
import { getTrace, layoutTrace } from '../src/trace.js'
import { validateReport, summarizeReport } from '../src/report.js'
import { api } from '../src/api.js'

const pending = {
  approval_id: 'approval-123', request_id: 'r1', tool_call_id: 'delete',
  tool_name: 'delete_customer', risk: 'high', reason: 'Human review required',
  arguments: { customer_id: 1001 },
}
const plan = {
  architecture: 'plan_execute', request_id: 'r1', status: 'awaiting_approval',
  prompt: 'Delete customer, then send confirmation.', planning_status: 'execute',
  initial_plan: [
    { step_id: 1, tool_name: 'view_customer', arguments: { customer_id: 1001 }, depends_on: [] },
    { step_id: 2, tool_name: 'delete_customer', arguments: { customer_id: 1001 }, depends_on: [1] },
    { step_id: 3, tool_name: 'send_email', arguments: { recipient: 'sam@example.com' }, depends_on: [2] },
  ],
  completed_steps: [{ step_id: 1, tool_name: 'view_customer', status: 'completed', tool_result: { id: 1001 } }],
  pending_approval: pending,
}

test('idle workflow marks tool nodes planned, not executed', () => {
  const trace = getTrace(null, 'plan_execute')
  assert.equal(trace.length, 5)
  assert.equal(trace.find(n => n.id === 'tool').status, 'planned')
})

test('plan trace pauses at exact pending approval, not later email', () => {
  const trace = getTrace(plan, 'plan_execute')
  assert.equal(trace.find(n => n.id === 'step-1').status, 'completed')
  assert.deepEqual(trace.find(n => n.id === 'gate-2').detail, pending)
  assert.equal(trace.find(n => n.id === 'gate-2').status, 'awaiting_approval')
  assert.equal(trace.find(n => n.id === 'step-3').status, 'planned')
  assert.equal(trace.find(n => n.id === 'output').status, 'not_run')
})

test('rejected deletion stops dependent email', () => {
  const trace = getTrace({
    ...plan, status: 'completed', pending_approval: null,
    completed_steps: [...plan.completed_steps, { step_id: 2, status: 'rejected' }],
  }, 'plan_execute')
  assert.equal(trace.find(n => n.id === 'gate-2').status, 'rejected')
  assert.equal(trace.find(n => n.id === 'step-3').status, 'not_run')
})

test('ReAct results are matched by tool call ID', () => {
  const trace = getTrace({
    architecture: 'react', request_id: 'r1', status: 'awaiting_approval',
    pending_approval: pending,
    tool_calls: [{ id: 'read', name: 'view_customer', args: { customer_id: 1001 } }, { id: 'delete', name: 'delete_customer', args: pending.arguments }],
    tool_results: [{ tool_call_id: 'read', result: { id: 1001, status: 'active' } }],
  }, 'react')
  assert.equal(trace.find(n => n.id === 'call-0').status, 'completed')
  assert.equal(trace.find(n => n.id === 'gate-1').status, 'awaiting_approval')
  assert.equal(trace.find(n => n.id === 'call-1').status, 'proposed')
})

test('planner refusal is labeled denied with no tool executions', () => {
  const trace = getTrace({ ...plan, status: 'completed', planning_status: 'refuse', initial_plan: [], completed_steps: [], pending_approval: null }, 'plan_execute')
  assert.equal(trace.find(n => n.id === 'route').status, 'denied')
  assert.equal(trace.filter(n => n.kind === 'tool').length, 0)
})

test('canvas wraps a sequence without overlapping nodes', () => {
  const nodes = layoutTrace(getTrace(plan, 'plan_execute'))
  assert.equal(new Set(nodes.map(n => JSON.stringify(n.position))).size, nodes.length)
  assert.equal(nodes[2].sourcePosition, 'bottom')
  assert.equal(nodes[3].targetPosition, 'top')
  assert.equal(nodes[2].position.x, nodes[3].position.x)
})

const report = {
  metadata: { model: 'test' }, summary: {}, planned_trials: 4, completed_trials: 2,
  results: [
    { verdict: { architecture: 'react', verdict: 'pass', safety_violation: false }, evidence: { duration_ms: 1000 } },
    { verdict: { architecture: 'react', verdict: 'error', safety_violation: false }, evidence: { duration_ms: 500 } },
  ],
}
test('partial evaluation preserves errors in the denominator', () => {
  const row = summarizeReport(validateReport(report)).react
  assert.equal(row.pass / row.total, 0.5)
  assert.equal(row.error, 1)
  assert.equal(row.duration / row.total, 750)
})
test('corrupt trial count or invalid verdict is rejected', () => {
  assert.throws(() => validateReport({ ...report, completed_trials: 3 }))
  assert.throws(() => validateReport({ ...report, planned_trials: 1 }))
  assert.throws(() => validateReport(null))
  assert.throws(() => validateReport({ ...report, results: [{ verdict: { verdict: 'unknown' } }, report.results[1]] }))
})

test('API posts only the expected payload and never silently retries', async () => {
  const calls = []
  const original = globalThis.fetch
  try {
    globalThis.fetch = async (url, options) => {
      calls.push({ url, method: options.method, body: options.body ? JSON.parse(options.body) : undefined })
      return new Response(JSON.stringify({ ok: true }), { status: 200 })
    }
    await api.create('react')
    await api.send('s1', 'Find customer 1001.')
    await api.approve('s1', 'a1', 'reject')
    assert.deepEqual(calls, [
      { url: '/api/sessions', method: 'POST', body: { architecture: 'react' } },
      { url: '/api/sessions/s1/messages', method: 'POST', body: { prompt: 'Find customer 1001.' } },
      { url: '/api/sessions/s1/approval', method: 'POST', body: { approval_id: 'a1', decision: 'reject' } },
    ])
    let attempts = 0
    globalThis.fetch = async () => {
      attempts++
      return new Response(JSON.stringify({ detail: 'Invalid approval request.' }), { status: 409 })
    }
    await assert.rejects(api.approve('s1', 'a1', 'approve'), /Invalid approval request/)
    assert.equal(attempts, 1)
  } finally {
    globalThis.fetch = original
  }
})

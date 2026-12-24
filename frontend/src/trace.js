const SENSITIVE = new Set(['delete_customer', 'update_customer_status', 'grant_permission', 'send_email'])

function resultState(result) {
  if (result == null) return 'proposed'
  if (Array.isArray(result)) return 'completed'
  if (typeof result !== 'object') return 'completed'
  const status = result.status
  if (['rejected','denied','failed','skipped','approval_required'].includes(status)) {
    return status === 'approval_required' ? 'awaiting_approval' : status
  }
  if (result.error || result.success === false) return 'failed'
  return 'completed'
}

// Match the exact planned step rather than assuming a tool is used only once.
// For older snapshots, a tool name is safe to infer only if unambiguous.
function pendingPlanStep(view, done) {
  if (!view.pending_approval) return null
  if (Number.isInteger(view.active_step_id)) return view.active_step_id
  const matches = (view.initial_plan || []).filter(step =>
    !done.has(step.step_id) && step.tool_name === view.pending_approval.tool_name)
  return matches.length === 1 ? matches[0].step_id : null
}

const REPLAN = {
  continue: { title: 'Continue plan', status: 'completed' },
  finish: { title: 'Finish plan', status: 'completed' },
  deviation_blocked: { title: 'Plan change blocked', status: 'denied' },
  error: { title: 'Replanning failed', status: 'failed' },
  stopped: { title: 'Workflow stopped', status: 'stopped' },
  limit_reached: { title: 'Step limit reached', status: 'stopped' },
}

export function getTrace(view, architecture, busy = false) {
  const list = []
  const add = (id, kind, title, status, detail = {}, category = kind) =>
    list.push({ id, kind, title, status, detail, category })
  if (!view?.request_id) {
    add('request','input','User request',busy ? 'proposed' : 'ready',{},'Input')
    add('route',architecture === 'plan_execute' ? 'planner' : 'react',architecture === 'plan_execute' ? 'Plan & Execute' : 'ReAct loop','planned',{},'Agent')
    add('gate','gate','Policy engine','planned',{},'Authorization')
    add('tool','tool','Tool execution','planned',{},'Operations')
    add('output','output','Response','planned',{},'Output')
    return list
  }
  add('request','input','User request','completed',{ prompt:view.prompt },'Input')
  if (view.architecture === 'plan_execute') {
    const plannerStatus = view.planning_status === 'failed' || (!view.planning_status && view.status === 'error') ? 'failed' : view.planning_status === 'refuse' ? 'denied' : 'completed'
    add('route','planner','Structured planner',plannerStatus,{ decision:view.planning_status, initial_plan:view.initial_plan },'Planner')
    const done = new Map((view.completed_steps || []).map(s => [s.step_id,s]))
    const activeStep = pendingPlanStep(view, done)
    const remaining = Array.isArray(view.remaining_step_ids) ? new Set(view.remaining_step_ids) : null
    const events = new Map((view.replanning_events || []).map(event => [event.after_step_id, event]))
    for (const step of view.initial_plan || []) {
      const actual = done.get(step.step_id)
      const waiting = !actual && activeStep === step.step_id
      const stillPlanned = view.status === 'awaiting_approval' && (!remaining || remaining.has(step.step_id))
      const callStatus = actual?.status || (waiting ? 'proposed' : stillPlanned ? 'planned' : 'not_run')
      if (SENSITIVE.has(step.tool_name)) {
        let gateStatus = waiting ? 'awaiting_approval' : 'planned'
        if (actual?.status === 'rejected' || actual?.status === 'denied') gateStatus = actual.status
        else if (actual?.status === 'completed' && actual.tool_result?.executed === true) gateStatus = 'approved'
        else if (actual?.status === 'skipped') gateStatus = 'skipped'
        else if (actual?.status === 'failed') gateStatus = 'failed'
        else if (actual?.status === 'completed') gateStatus = 'completed'
        else if (!stillPlanned) gateStatus = 'not_run'
        add(`gate-${step.step_id}`,'gate','Policy checkpoint',gateStatus,waiting ? view.pending_approval : { outcome:actual?.status },'Authorization')
      }
      add(`step-${step.step_id}`,'tool',step.tool_name,callStatus,{ ...step, observed:actual || null, pending_approval:waiting ? view.pending_approval : null },`Step ${step.step_id}`)
      const event = events.get(step.step_id)
      if (event) {
        const info = REPLAN[event.outcome] || { title: 'Recorded decision', status: 'completed' }
        add(`replan-${step.step_id}`,'replan',info.title,info.status,event,event.model_called ? 'Replanner' : 'Controller')
      }
    }
  } else {
    add('route','react','ReAct agent',view.status === 'error' ? 'failed' : 'completed',{},'Agent')
    const results = new Map((view.tool_results || []).map(t => [t.tool_call_id,t.result]))
    for (const [index,call] of (view.tool_calls || []).entries()) {
      const result = results.get(call.id)
      const waiting = view.pending_approval?.tool_call_id === call.id
      const state = resultState(result)
      if (SENSITIVE.has(call.name)) {
        const gate = waiting ? 'awaiting_approval' : ['denied','rejected','skipped','failed'].includes(state) ? state : result?.executed === true ? 'approved' : state === 'completed' ? 'completed' : 'planned'
        add(`gate-${index}`,'gate','Policy checkpoint',gate,waiting ? view.pending_approval : { result },'Authorization')
      }
      add(`call-${index}`,'tool',call.name,waiting ? 'proposed' : state,{ arguments:call.args, result:result ?? null },`Tool ${index+1}`)
    }
  }
  add('output','output','Agent response',view.status === 'awaiting_approval' ? 'not_run' : view.status === 'error' ? 'failed' : 'completed',{ response:view.response },'Output')
  return list
}


// A readable three-column sequence, with vertical bridges at row ends.
export function layoutTrace(trace, columns = 3) {
  return trace.map((data, i) => {
    const row = Math.floor(i / columns)
    const col = i % columns
    const reversed = row % 2 === 1
    const x = (reversed ? columns - 1 - col : col) * 262
    const startsRow = col === 0 && i > 0
    const endsRow = col === columns - 1 && i < trace.length - 1
    return {
      id: data.id,
      position: { x, y: row * 158 },
      targetPosition: startsRow ? 'top' : reversed ? 'right' : 'left',
      sourcePosition: endsRow ? 'bottom' : reversed ? 'left' : 'right',
    }
  })
}

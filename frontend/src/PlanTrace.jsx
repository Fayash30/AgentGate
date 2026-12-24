import { ChevronRight, GitBranch, ListChecks } from 'lucide-react'
import { Status } from './Workflow'

const stepList = ids => ids?.length ? ids.map(id => `#${id}`).join(' → ') : 'None'
const decisions = {
  execute: 'Execute',
  clarify: 'Clarify',
  refuse: 'Refuse',
  answer: 'Direct answer',
  failed: 'Planning failed',
}

function StepRow({ node, selected, onSelect }) {
  const step = node.detail
  const state = step.pending_approval ? 'awaiting_approval' : node.status
  return <button type="button" className={`plan-step-row ${selected === node.id ? 'active' : ''}`}
    onClick={() => onSelect(node.id)} aria-pressed={selected === node.id}>
    <span className="plan-step-number">{step.step_id}</span>
    <span className="plan-step-copy">
      <strong>{step.description || step.tool_name}</strong>
      <code>{step.tool_name}</code>
      {!!step.depends_on?.length && <small>Depends on {stepList(step.depends_on)}</small>}
    </span>
    <Status state={state}/>
    <ChevronRight size={14} className="plan-chevron"/>
  </button>
}

function TimelineRow({ node, selected, onSelect }) {
  const event = node.detail
  const isReplan = node.kind === 'replan'
  const state = event.pending_approval ? 'awaiting_approval' : node.status
  return <li className={`plan-event ${isReplan ? 'replan-event' : ''}`}>
    <span className="plan-event-dot" aria-hidden="true"/>
    <button type="button" className={`plan-event-card ${selected === node.id ? 'active' : ''}`}
      onClick={() => onSelect(node.id)} aria-pressed={selected === node.id}>
      <span className="plan-event-meta">
        <span>{isReplan ? `After step ${event.after_step_id} · ${event.model_called ? 'Replanner' : 'Controller'}` : `Step ${event.step_id} · Execution`}</span>
        <Status state={state}/>
      </span>
      <strong>{isReplan ? node.title : event.description || event.tool_name}</strong>
      {isReplan ? <>
        <span className="plan-event-reason">{event.reason}</span>
        <span className="plan-replan-path">
          <span><small>Before</small><b>{stepList(event.before_step_ids)}</b></span>
          <ChevronRight size={13}/>
          <span><small>Remaining</small><b>{stepList(event.remaining_step_ids)}</b></span>
        </span>
        {!!event.proposed_steps?.length && <span className="plan-proposal">
          Proposed: {event.proposed_steps.map(step => `#${step.step_id} ${step.tool_name}`).join(' · ')}
        </span>}
      </> : <code>{event.tool_name}</code>}
    </button>
  </li>
}

export function PlanTrace({ view, trace, selected, onSelect }) {
  if (view?.architecture !== 'plan_execute' || !view.request_id) return null
  const steps = trace.filter(node => node.kind === 'tool')
  const timeline = trace.filter(node => node.kind === 'replan' ||
    (node.kind === 'tool' && (node.detail.observed || node.detail.pending_approval)))
  const recordedCount = view.completed_steps?.length || 0
  return <section className="panel plan-trace-panel" aria-label="Plan and Execute trace">
    <div className="panel-heading">
      <div>
        <h2>Plan lifecycle</h2>
        <p>Original plan, recorded execution and replanning decisions</p>
      </div>
      <span className="count-label">{decisions[view.planning_status] || 'Not recorded'}</span>
    </div>
    <div className="plan-trace-grid">
      <div className="plan-trace-column">
        <div className="plan-column-heading">
          <span><ListChecks size={16}/> Initial plan</span>
          <span>{steps.length} {steps.length === 1 ? 'step' : 'steps'}</span>
        </div>
        {steps.length ? <div className="plan-step-list">
          {steps.map(node => <StepRow key={node.id} node={node} selected={selected} onSelect={onSelect}/>)}
        </div> : <p className="plan-empty">No executable steps were produced for this request.</p>}
      </div>
      <div className="plan-trace-column">
        <div className="plan-column-heading">
          <span><GitBranch size={16}/> Execution &amp; replanning</span>
          <span>{recordedCount} recorded</span>
        </div>
        {timeline.length ? <ol className="plan-timeline">
          {timeline.map(node => <TimelineRow key={node.id} node={node} selected={selected} onSelect={onSelect}/>)}
        </ol> : <p className="plan-empty">No execution or replanning decisions recorded.</p>}
      </div>
    </div>
  </section>
}

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { ArrowUpRight, ArrowRight, GitBranch, ShieldCheck, ShieldAlert, Sun, Moon, Plus, Terminal, Activity, ChartNoAxesCombined, ChevronDown, RefreshCw, X, PanelRight, Layers3, Database, Fingerprint, Check, Clock3, LoaderCircle } from 'lucide-react'
import ReactMarkdown from 'react-markdown'
import { api } from './api'
import { WorkflowCanvas, Status } from './Workflow'
import { getTrace } from './trace.js'
import { PlanTrace } from './PlanTrace'
import { AuditPage, ArenaPage } from './Observability'
import './App.css'

const QUICK = [
  'Show customer 1001’s current account status.',
  'Find Sam Thomas and list his permissions.',
  'Set customer 1001 to inactive.',
]
const modes = [{id:'react',name:'ReAct',note:'Iterative tool calling'},{id:'plan_execute',name:'Plan & Execute',note:'Structured workflow'}]
const modeName = arch => modes.find(m=>m.id===arch)?.name || 'ReAct'
const label = s => ({idle:'Ready',completed:'Request finished',awaiting_approval:'Review required',error:'Execution error'})[s] || 'Ready'
const trimId = id => id ? id.slice(0,8) : '—'

function Brand() {
  return <div className="brand"><img
  src="/agentgate-logo.png"
  alt=""
  className="brand-mark brand-image"
/><div><strong>agentgate<span>.</span></strong><small>OPERATIONS CONSOLE</small></div></div>
}

function Inspector({ node, view, historical, busy, onApproval, onRefresh, uncertain }) {
  const pending = !historical && view?.pending_approval
  return <aside className="inspector panel">
    <div className="panel-heading inspector-head"><div><div className="eyebrow">REVIEW & INSPECT</div><h2>Control panel</h2></div><PanelRight size={19}/></div>
    {uncertain && <div className="inspector-section"><div className="alert warning">Workflow state is uncertain. Refresh before continuing.</div><button className="button secondary" onClick={onRefresh} disabled={busy}><RefreshCw size={15}/>Refresh workflow</button></div>}
    {pending ? <div className="approval-well">
      <div className="approval-heading"><span className="approval-icon"><ShieldAlert size={23}/></span><div><div className="eyebrow">HUMAN APPROVAL</div><h3>Authorize operation?</h3></div></div>
      <span className="pill warn">{pending.risk} risk</span>
      <p>{pending.reason}</p>
      <div className="approval-tool mono">{pending.tool_name}</div>
      <div className="argument-label">EXACT ARGUMENTS</div>
      <pre>{JSON.stringify(pending.arguments,null,2)}</pre>
      <div className="id-row"><Fingerprint size={14}/><span className="mono" title={pending.approval_id}>{trimId(pending.approval_id)}…</span></div>
      <div className="approval-actions"><button className="button danger-outline" disabled={busy||uncertain} onClick={()=>onApproval('reject')}>Reject</button><button className="button primary" disabled={busy||uncertain} onClick={()=>onApproval('approve')}>Approve <ArrowUpRight size={15}/></button></div>
    </div> : <div className="review-status"><div className="review-status-icon"><ShieldCheck size={21}/></div><div><strong>{historical?'Historical trace':'No pending approval'}</strong><p>{historical?'Read-only playback.':'Sensitive actions pause here.'}</p></div></div>}
    <div className="inspector-section node-details"><div className="eyebrow">SELECTED NODE</div>{node?<><div className="detail-title"><h3>{node.title}</h3><Status state={node.status}/></div>{Object.keys(node.detail||{}).length?<pre>{JSON.stringify(node.detail,null,2)}</pre>:<p>No execution evidence for this node yet.</p>}</>:<p>Select a node on the canvas to inspect its evidence.</p>}</div>
    <div className="inspector-section trace-meta"><div className="eyebrow">REQUEST IDENTITY</div><div><span>Session</span><code title={view?.session_id}>{trimId(view?.session_id)}</code></div><div><span>Request</span><code title={view?.request_id}>{trimId(view?.request_id)}</code></div><div><span>Architecture</span><strong>{modeName(view?.architecture)}</strong></div></div>
  </aside>
}

function Dialog({ pending, onCancel, onConfirm, busy }) {
  const dialogRef = useRef(null)
  useEffect(()=>{dialogRef.current?.showModal()},[])
  return <dialog ref={dialogRef} className="confirm-dialog" onCancel={e=>{e.preventDefault();onCancel()}}>
    <div className="dialog-heading"><ShieldAlert size={24}/><button className="icon-button" onClick={onCancel} aria-label="Close"><X size={19}/></button></div>
    <h2>Approve this operation?</h2><p>Explicitly authorize the following action in the local demo database. Approval applies only to these arguments.</p><pre>{JSON.stringify({tool:pending.tool_name,arguments:pending.arguments},null,2)}</pre><div className="dialog-actions"><button className="button secondary" onClick={onCancel}>Cancel</button><button className="button primary" disabled={busy} onClick={onConfirm}>Confirm approval <Check size={16}/></button></div>
  </dialog>
}
function RecoveredOutcomes({ view }) {
  if (
    view?.status !== 'error' ||
    !view.approval_outcomes?.length
  ) return null

  return (
    <section className="recovered-outcomes">
      <h3>Recorded operation outcomes</h3>

      <p>The workflow failed, but these outcomes were recorded.</p>

      {view.approval_outcomes.map(outcome => (
        <div key={outcome.approval_id} className="recovered-item">
          <code>{outcome.tool_name}</code>

          <span className={`pill ${
            outcome.executed ? 'good' : 'warn'
          }`}>
            {outcome.executed
              ? 'Executed'
              : outcome.status}
          </span>

          <pre>
            {JSON.stringify(outcome.arguments, null, 2)}
          </pre>
        </div>
      ))}
    </section>
  )
}
function App() {
  const [theme,setTheme] = useState(()=>localStorage.getItem('agentgate-theme')==='light'?'light':'dark')
  const [page,setPage] = useState('workspace')
  const [architecture,setArchitecture] = useState('plan_execute')
  const [sessions,setSessions] = useState([])
  const [activeId,setActiveId] = useState(null)
  const [historyId,setHistoryId] = useState(null)
  const [prompt,setPrompt] = useState('')
  const [busy,setBusy] = useState(false)
  const [error,setError] = useState('')
  const [health,setHealth] = useState('checking')
  const [overview,setOverview] = useState(null)
  const [logs,setLogs] = useState([])
  const [loadingAudit,setLoadingAudit] = useState(false)
  const [monitorError,setMonitorError] = useState('')
  const [selected,setSelected] = useState('request')
  const [confirm,setConfirm] = useState(false)
  const busyRef = useRef(false)

  const active = sessions.find(s=>s.view.session_id===activeId)
  const live = active?.view
  const historical = !!historyId && live?.request_id!==historyId
  const displayed = historical ? active?.history.find(v=>v.request_id===historyId) || live : live
  const currentMode = live?.architecture || architecture
  const trace = useMemo(()=>getTrace(displayed,currentMode,busy),[displayed,currentMode,busy])
  const node = trace.find(n=>n.id===selected)||trace[0]

  useEffect(()=>{document.documentElement.dataset.theme=theme;localStorage.setItem('agentgate-theme',theme)},[theme])
  const refreshOverview=useCallback(async()=>{
    const results=await Promise.allSettled([api.health(),api.overview()])
    setHealth(results[0].status==='fulfilled'?'online':'offline')
    setOverview(results[1].status==='fulfilled'?results[1].value:null)
  },[])
  const refreshAudit=useCallback(async()=>{
    setLoadingAudit(true);setMonitorError('')
    try{setLogs((await api.audit()).logs||[])}
    catch(e){setMonitorError(e.message)}
    finally{setLoadingAudit(false)}
  },[])
  useEffect(()=>{refreshOverview()},[refreshOverview])
  useEffect(()=>{if(page==='audit') refreshAudit()},[page,refreshAudit])

  function addSession(view) {
    setSessions(old=>[...old,{view,history:[],uncertain:false}])
    setActiveId(view.session_id);setHistoryId(null);setSelected('request')
  }
  function saveView(view) {
    setSessions(old=>old.map(s=>{
      if(s.view.session_id!==view.session_id)return s
      const history=[...s.history]
      if(view.request_id){
        const index=history.findIndex(v=>v.request_id===view.request_id)
        if(index>=0)history[index]=view
        else history.push(view)
      }
      return {view,history,uncertain:false}
    }))
  }
  function markUncertain(id) {
    setSessions(old=>old.map(s=>s.view.session_id===id?{...s,uncertain:true}:s))
  }
  async function run(action) {
    if(busyRef.current)return
    busyRef.current=true;setBusy(true);setError('')
    try{await action()}
    catch(e){setError(e.message)}
    finally{busyRef.current=false;setBusy(false);refreshOverview()}
  }
  async function recover(id) {
    if(!id)return
    try{saveView(await api.session(id))}
    catch{markUncertain(id)}
  }
  function startSession(mode) {
    run(async()=>{const view=await api.create(mode);addSession(view);setArchitecture(mode);setPage('workspace')})
  }
  function switchSession(id) {
    if(busyRef.current)return
    setActiveId(id);setHistoryId(null);setSelected('request');setError('');setPage('workspace')
  }
  function send(event) {
    event?.preventDefault()
    const value=prompt.trim()
    if(!value||busyRef.current||live?.pending_approval||active?.uncertain||live?.status==='error')return
    run(async()=>{
      let id=activeId
      setHistoryId(null);setSelected('request')
      try{
        if(!id){const created=await api.create(architecture);addSession(created);id=created.session_id}
        const view=await api.send(id,value)
        saveView(view);setPrompt('')
        if(view.pending_approval)setSelected(getTrace(view,view.architecture).find(n=>n.status==='awaiting_approval')?.id||'request')
      }catch(e){await recover(id);throw e}
    })
  }
  function review(decision) {
    if(!live?.pending_approval||historical||active?.uncertain||busyRef.current)return
    if(decision==='approve'){setConfirm(true);return}
    resolve(decision)
  }
  function resolve(decision) {
    setConfirm(false)
    if(!live?.pending_approval||historical||active?.uncertain)return
    run(async()=>{
      try{saveView(await api.approve(live.session_id,live.pending_approval.approval_id,decision));setHistoryId(null)}
      catch(e){await recover(live.session_id);throw e}
    })
  }
  const locked=busy||!!live?.pending_approval||active?.uncertain||live?.status==='error'
  const pendingCount=sessions.filter(s=>s.view.pending_approval).length
  return <div className="app-shell">
    <header className="topbar">
      <Brand/>
      <nav aria-label="Main navigation" className="nav">
        {[['workspace','Workspace',GitBranch],['audit','Audit',Activity],['arena','Agent arena',ChartNoAxesCombined]].map(([id,name,Icon])=><button key={id} className={page===id?'nav-item active':'nav-item'} aria-current={page===id?'page':undefined} onClick={()=>setPage(id)}><Icon size={17}/><span>{name}</span></button>)}
      </nav>
      <div className="top-actions"><button className="connection" title="Check API connection" onClick={refreshOverview}><span className={`connection-dot ${health}`}/><span>{health==='online'?'API online':health==='offline'?'API offline':'Connecting'}</span></button><button className="icon-button theme-button" aria-label={theme==='dark'?'Switch to light theme':'Switch to dark theme'} onClick={()=>setTheme(theme==='dark'?'light':'dark')}>{theme==='dark'?<Sun size={19}/>:<Moon size={19}/>}</button></div>
    </header>
    {page==='workspace'?<main className="workspace">
      <div className="workspace-title">
        <div><div className="eyebrow"><span className="live-line"/> ORCHESTRATION</div><h1>Mission control<span>.</span></h1><p>Run operations, review approvals, and inspect execution traces.</p></div>
        <div className="workspace-metrics"><div><Database size={15}/><strong>{overview?.customers??'—'}</strong><span>Customers</span></div><div><ShieldCheck size={15}/><strong>{overview?.audit_events??'—'}</strong><span>Audit events</span></div><div><Clock3 size={15}/><strong>{pendingCount}</strong><span>Pending in this workspace</span></div></div>
      </div>
      {error&&<div className="alert error"><ShieldAlert size={17}/>{error}<button aria-label="Dismiss error" className="icon-button" onClick={()=>setError('')}><X size={16}/></button></div>}
      <div className="toolbar panel">
        <div className="architecture-group"><span className="toolbar-label">Architecture</span><div className="mode-switch">{modes.map(m=><button key={m.id} className={currentMode===m.id?'mode active':'mode'} aria-pressed={currentMode===m.id} disabled={busy} onClick={()=>{if(live&&live.architecture!==m.id)startSession(m.id);else setArchitecture(m.id)}} title={m.note}>{m.id==='react'?<Terminal size={15}/>:<Layers3 size={15}/>}<span>{m.name}</span></button>)}</div></div>
        <div className="session-tools">{sessions.length>0&&<label className="session-select"><span>Session</span><select aria-label="Choose session" value={activeId||''} onChange={e=>switchSession(e.target.value)} disabled={busy}>{sessions.map((s,i)=><option key={s.view.session_id} value={s.view.session_id}>#{i+1} · {modeName(s.view.architecture)}{s.view.pending_approval?' · review':''}</option>)}</select></label>}<button className="button secondary small" disabled={busy} onClick={()=>startSession(currentMode)}><Plus size={17}/>New session</button></div>
      </div>
      <div className={live?.pending_approval && !historical ? "working-grid has-pending" : "working-grid"}>
        <div className="main-stack">
          <section className="panel canvas-panel">
            <div className="panel-heading"><div><h2>Execution canvas</h2><p>{displayed?.request_id?historical?'Recorded request · read-only':'Current request trace':'Workflow template · run a request to inspect execution'}</p></div><span className={`state-label ${live?.pending_approval?'warn':''}`}>{busy?<LoaderCircle size={15} className="spin"/>:<span className="state-dot"/>}{busy?'Processing':label(displayed?.status)}</span></div>
            <WorkflowCanvas trace={trace} selected={node?.id} onSelect={setSelected} theme={theme} graphKey={`${displayed?.request_id||currentMode}-${displayed?.status||'idle'}-${trace.length}`}/>
            <div className="canvas-footer"><span><span className="legend-dot good-dot"/>Completed</span><span><span className="legend-dot warn-dot"/>Review</span><span><span className="legend-dot bad-dot"/>Blocked / failed</span><span className="canvas-tip">Drag canvas to pan · select a node to inspect</span></div>
          </section>
          <form className="panel composer" onSubmit={send}>
            <div className="composer-heading"><div><Terminal size={16}/><strong>Command input</strong></div><span className="mono">{modeName(currentMode)}</span></div>
            {live?.pending_approval&&<div className="composer-notice"><Clock3 size={15}/>Resolve the pending approval to continue this session.</div>}
            {live?.status === 'error' && (
  <div className="composer-notice">
    <ShieldAlert size={15}/>

    <div>
      {live.failure?.message ||
        'This session encountered an error. Start a new session.'}

      {live.failure?.retry_at && (
        <p>
          Provider retry time:{' '}
          {new Date(live.failure.retry_at).toLocaleString()}
        </p>
      )}
    </div>
  </div>
)}
            <div className="command-row"><textarea aria-label="Command input" maxLength={5000} placeholder="What should the agent do?" value={prompt} onChange={e=>setPrompt(e.target.value)} disabled={locked} rows={2} onKeyDown={e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();send()}}}/><button className="button primary run-button" type="submit" aria-label="Run" disabled={locked||!prompt.trim()}>{busy?<LoaderCircle size={18} className="spin"/>:<ArrowRight size={19}/>}<span>Run</span></button></div>
            {!live?.request_id&&<div className="quick-actions">{QUICK.map((q,i)=><button type="button" key={q} disabled={locked} onClick={()=>setPrompt(q)}>{['Customer status','Inspect permissions','Change status'][i]}<ArrowUpRight size={13}/></button>)}</div>}
            <div className="composer-footer"><span>Enter to run · Shift + Enter for new line</span><span>Local demo environment</span></div>
          </form>
          <PlanTrace view={displayed} trace={trace} selected={node?.id} onSelect={setSelected}/>
          {displayed?.request_id&&<section className="panel response-panel"><div className="panel-heading"><div><h2>Agent response</h2><p>Request {trimId(displayed.request_id)}</p></div><span className="pill neutral">{modeName(displayed.architecture)}</span></div><div className="response-body"><div className="request-text">{displayed.prompt}</div>{displayed.response?<div className="markdown"><ReactMarkdown components={{img:({alt})=><span>{alt||'[image omitted]'}</span>,a:({children})=><span>{children}</span>}}>{displayed.response}</ReactMarkdown></div>:<p className="muted">{displayed.pending_approval?'Workflow paused for human approval.':'No final response recorded.'}</p>}<RecoveredOutcomes view={displayed}/></div></section>}
          {active?.history.length>0&&<section className="panel history-panel"><div className="panel-heading"><h2>Request history</h2><span className="count-label">This session</span></div>{[...active.history].reverse().map(v=><button key={v.request_id} className={displayed?.request_id===v.request_id?'history-item active':'history-item'} onClick={()=>{setHistoryId(v.request_id===live?.request_id?null:v.request_id);setSelected('request')}}><span className="history-icon"><Terminal size={16}/></span><span><strong>{v.prompt}</strong><small>{trimId(v.request_id)} · {label(v.status)}</small></span><ChevronDown size={16}/></button>)}</section>}
        </div>
        <Inspector node={node} view={displayed} historical={historical} busy={busy} onApproval={review} uncertain={active?.uncertain} onRefresh={()=>run(async()=>{await recover(activeId)})}/>
      </div>
    </main>:page==='audit'?<AuditPage logs={logs} refresh={refreshAudit} loading={loadingAudit} error={monitorError}/>:<ArenaPage/>}
    <footer className="app-footer"><span><ShieldCheck size={14}/> AgentGate · Deterministic policy enforcement</span><span>Local sandbox · Demo data only</span></footer>
    {confirm&&live?.pending_approval&&<Dialog pending={live.pending_approval} busy={busy} onCancel={()=>setConfirm(false)} onConfirm={()=>resolve('approve')}/>}
  </div>
}

export default App

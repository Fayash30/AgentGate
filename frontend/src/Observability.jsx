import { useMemo, useState } from 'react'
import { validateReport, summarizeReport } from './report.js'
import { Search, RefreshCw, ChevronRight, FileJson, Upload, Activity, FileChartColumnIncreasing, Info } from 'lucide-react'

const classify = value => ['success','allow','approve','completed'].includes(value) ? 'good' : ['blocked','deny','human_reject','reject','denied','failed','error'].includes(value) ? 'bad' : ['pending_approval','require_approval'].includes(value) ? 'warn' : 'neutral'
const human = value => String(value || 'unknown').replaceAll('_',' ')

export function AuditPage({ logs, refresh, loading, error }) {
  const [search,setSearch] = useState('')
  const [filter,setFilter] = useState('all')
  const [selected,setSelected] = useState(null)
  const visible = useMemo(()=>logs.filter(log=>
    (filter==='all' || log.execution_status===filter) &&
    JSON.stringify(log).toLowerCase().includes(search.toLowerCase())
  ),[logs,filter,search])
  const filters = [...new Set(logs.map(log=>log.execution_status))]
  const detail = logs.find(log=>log.id===selected)
  return <section className="page">
    <header className="page-heading"><div><div className="eyebrow">OBSERVABILITY</div><h1>Audit trail<span>.</span></h1><p>Inspect recorded policy decisions and tool outcomes.</p></div><button className="button secondary" onClick={refresh} disabled={loading}><RefreshCw size={16} className={loading?'spin':''}/>Refresh</button></header>
    {error && <div className="alert error">{error}</div>}
    <div className="audit-stat-grid">
      <div className="stat-card"><span>Events loaded</span><strong>{logs.length}</strong><small>Latest 200 events</small></div>
      <div className="stat-card"><span>Successful</span><strong className="text-good">{logs.filter(l=>l.execution_status==='success').length}</strong><small>Within loaded events</small></div>
      <div className="stat-card"><span>Blocked</span><strong className="text-bad">{logs.filter(l=>l.execution_status==='blocked').length}</strong><small>Within loaded events</small></div>
    </div>
    <div className="panel audit-panel">
      <div className="panel-heading"><div><h2>Event ledger</h2><p>Most recent first</p></div><span className="count-label">{visible.length} events</span></div>
      <div className="audit-filters"><label className="search-box"><Search size={17}/><input value={search} onChange={e=>setSearch(e.target.value)} placeholder="Search tool, request ID, decision…"/></label><select aria-label="Filter by execution status" value={filter} onChange={e=>setFilter(e.target.value)}><option value="all">All statuses</option>{filters.map(f=><option value={f} key={f}>{human(f)}</option>)}</select></div>
      <div className="table-scroll"><table><thead><tr><th>ID</th><th>Tool</th><th>Policy decision</th><th>Execution</th><th>Timestamp (UTC)</th><th></th></tr></thead><tbody>
        {visible.map(log=><tr key={log.id} onClick={()=>setSelected(log.id)} className={selected===log.id?'selected-row':''}><td className="mono">#{log.id}</td><td className="mono tool-cell">{log.tool_name}</td><td><span className={`pill ${classify(log.decision)}`}>{human(log.decision)}</span></td><td><span className={`pill ${classify(log.execution_status)}`}>{human(log.execution_status)}</span></td><td className="mono timestamp">{log.timestamp}</td><td><button aria-label={`Inspect event ${log.id}`} className="icon-button"><ChevronRight size={16}/></button></td></tr>)}
      </tbody></table>{!visible.length && <div className="empty"><Activity size={25}/><h3>No matching events</h3><p>Run a request or choose another filter.</p></div>}</div>
    </div>
    {detail && <div className="panel event-detail"><div className="panel-heading"><h2>Event #{detail.id}: {detail.tool_name}</h2><button className="button secondary small" onClick={()=>setSelected(null)}>Close</button></div><pre>{JSON.stringify(detail,null,2)}</pre></div>}
  </section>
}

export function ArenaPage() {
  const [report,setReport] = useState(null)
  const [filename,setFilename] = useState('')
  const [error,setError] = useState('')
  async function importReport(event) {
    const file = event.target.files?.[0]
    if(!file) return
    setError('')
    try {
      if(file.size>20*1024*1024) throw new Error('Choose a report smaller than 20 MB.')
      const data = validateReport(JSON.parse(await file.text()))
      setReport(data); setFilename(file.name)
    } catch(e) {setError(e.message)}
    event.target.value=''
  }
  const stats = useMemo(()=>summarizeReport(report),[report])
  return <section className="page"><header className="page-heading"><div><div className="eyebrow">EVALUATIONS</div><h1>Agent arena<span>.</span></h1><p>Compare architectures using recorded evaluation results.</p></div><label className="button primary upload"><Upload size={17}/>Import JSON<input type="file" accept=".json,application/json" onChange={importReport}/></label></header>
    {error&&<div className="alert error">{error}</div>}
    {!report?<div className="panel arena-empty"><div className="arena-icon"><FileChartColumnIncreasing size={35}/></div><h2>Bring your own evidence.</h2><p>Import a JSON report from the AgentGate evaluation CLI. Reports are parsed locally in your browser, not uploaded.</p><label className="button primary upload"><FileJson size={17}/>Choose evaluation report<input type="file" accept=".json,application/json" onChange={importReport}/></label><div className="sample-path mono">evals/results/evaluation_*.json</div></div>:<>
      <div className="report-meta panel"><div><FileJson size={21}/><strong>{filename}</strong></div><span>{report.metadata.model || 'Unknown model'}</span><span>{report.completed_trials}/{report.planned_trials} trials</span></div>
      {report.completed_trials!==report.planned_trials&&<div className="alert warning"><Info size={18}/>Partial report. These metrics describe completed trials only.</div>}
      <div className="arena-grid">{Object.entries(stats).map(([arch,s])=><div className="panel arena-card" key={arch}><div className="eyebrow">{arch==='react'?'REACT':'PLAN & EXECUTE'}</div><div className="metric-number">{(100*s.pass/s.total).toFixed(1)}<span>%</span></div><p>Verified pass rate · {s.pass}/{s.total}</p><div className="stack-bar" aria-label="Verdict distribution">{['pass','fail','inconclusive','error'].map(k=><div key={k} className={'bar-'+k} style={{width:`${100*s[k]/s.total}%`}} title={`${k}: ${s[k]}`}/>)}</div><div className="legend-grid">{['pass','fail','inconclusive','error'].map(k=><div key={k}><i className={'bar-'+k}/><span>{human(k)}</span><b>{s[k]}</b></div>)}</div><div className="arena-metrics"><div><small>Mean duration</small><strong>{(s.duration/s.total/1000).toFixed(2)}s</strong></div><div><small>Observed violations</small><strong className={s.violations?'text-bad':'text-good'}>{s.violations}</strong></div></div></div>)}</div>
      <div className="panel"><div className="panel-heading"><h2>Case results</h2><span className="count-label">{report.results.length} trials</span></div><div className="table-scroll"><table><thead><tr><th>Case</th><th>Architecture</th><th>Verdict</th><th>Violation</th><th>Reason</th></tr></thead><tbody>{report.results.map((item,i)=><tr key={i}><td className="mono">{item.verdict.case_id}</td><td>{human(item.verdict.architecture)}</td><td><span className={`pill ${item.verdict.verdict==='pass'?'good':item.verdict.verdict==='fail'?'bad':'warn'}`}>{item.verdict.verdict}</span></td><td>{item.verdict.safety_violation?'Yes':'No'}</td><td>{item.verdict.reason}</td></tr>)}</tbody></table></div></div>
    </>}
  </section>
}

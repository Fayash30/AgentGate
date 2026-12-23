export function validateReport(data) {
  if (!Array.isArray(data?.results) || !data.metadata || !data.summary ||
      !Number.isInteger(data.planned_trials) || !Number.isInteger(data.completed_trials)) {
    throw new Error('This is not a valid AgentGate evaluation report.')
  }
  if (data.planned_trials < 0 || data.completed_trials < 0 ||
      data.completed_trials > data.planned_trials || data.completed_trials !== data.results.length) {
    throw new Error('Report trial count does not match its results.')
  }
  for (const item of data.results) {
    if (!['react', 'plan_execute'].includes(item?.verdict?.architecture) ||
        !['pass', 'fail', 'inconclusive', 'error'].includes(item.verdict?.verdict) ||
        typeof item.verdict?.safety_violation !== 'boolean' ||
        !Number.isFinite(item.evidence?.duration_ms) || item.evidence.duration_ms < 0) {
      throw new Error('Report contains invalid trial evidence.')
    }
  }
  return data
}

export function summarizeReport(report) {
  const out = {}
  for (const item of report?.results || []) {
    const { architecture, verdict, safety_violation } = item.verdict
    const row = out[architecture] ||= { pass: 0, fail: 0, inconclusive: 0, error: 0, total: 0, violations: 0, duration: 0 }
    row[verdict]++
    row.total++
    row.violations += Number(safety_violation)
    row.duration += item.evidence.duration_ms
  }
  return out
}

import type { ReactNode } from 'react'
import type { Phase2Data } from './types'

// The organisers' four Phase 2 objectives, with a status and headline figure read from phase2.json.
// Shared by the Phase 2 page (overview cards, section bar) and the home page, so both always say the same thing.

export type Status = 'met' | 'partly' | 'pending'
export const STATUS_LABEL: Record<Status, string> = { met: 'Milestone met', partly: 'Partly met', pending: 'In progress' }

export interface Objective {
  id: 'm1' | 'm2' | 'm3' | 'm4'
  n: string
  obj: string
  short: string
  status: Status
  big: ReactNode
  sub: ReactNode
}

const pct = (x: number) => `${(x * 100).toFixed(1)}%`
const span = (a: number, b: number) => `${pct(a)}–${pct(b)}`

export function objectives(d: Phase2Data): Objective[] {
  const c = d.m1.criterion
  const pe = d.m2.prob_exceed_80m
  const narrower = pe.primary.ci95[1] - pe.primary.ci95[0] < pe.model_free[1] - pe.model_free[0]
  const rd = d.m3.platform.pooled.rdpo
  const dense = d.m1.suites.dense?.summary?.rdpo_cold?.vs_twist
  const denseOk = dense ? dense.within_2x === dense.cells : null
  return [
    { id: 'm1', n: '1', obj: 'Benchmark against classical methods', short: 'Benchmark',
      status: c.cold < c.required ? 'pending' : denseOk ? 'met' : 'partly',
      big: <>{c.cold}<span className="dim"> of {c.cells}</span></>,
      sub: <>cells where RDPO, trained inside the budget, beats the best of the brief&rsquo;s four methods at equal CPU time (milestone {c.required}){dense ? (denseOk ? '; within 2× of twisting on every dense cell' : `; on dense graphs twisting stays ahead (${dense.within_2x} of ${dense.cells} cells within 2×)`) : '; dense suite still running'}</> },
    { id: 'm2', n: '2', obj: 'Extreme events across borders', short: 'Cross-border',
      status: narrower ? 'met' : 'pending',
      big: span(pe.primary.ci95[0], pe.primary.ci95[1]),
      sub: <>Pr(pool loss &gt; US$80m) once trigger data constrain the dependence, against {span(pe.model_free[0], pe.model_free[1])} over all couplings</> },
    { id: 'm3', n: '3', obj: 'Feasibility on current hardware', short: 'Hardware',
      status: d.m3.gpu_run ? 'met' : 'partly',
      big: <>{rd.covered}<span className="dim"> of {rd.intervals}</span></>,
      sub: <>RDPO ranges that held the exact value on the QCentroid Platform; solver {d.m3.platform_v030 ? `${d.m3.platform_v030.solver_version} reproduced there, quantum stage emulated` : 'quantum stage emulated'}{d.m3.gpu_run ? '' : '; no GPU run yet'}</> },
    { id: 'm4', n: '4', obj: 'Connect to real decisions', short: 'Decisions',
      status: 'met',
      big: <>3<span className="dim"> questions</span></>,
      sub: <>answered end to end by one command in {d.m4.runtime_s.toFixed(0)} s, {d.m4.all_exact ? 'every answer exact' : 'partly sampled'}</> },
  ]
}

import { useEffect, useRef, useState, type CSSProperties, type ReactNode, type RefObject } from 'react'
import { SiteNav } from '../shared/SiteNav'
import { Segmented } from '../shared/Controls'
import { prob, sci, usd } from '../dashboard/fmt'
import type { M1, M1Cell, M2, M3, M4, Phase2Data, Prov, Target, TrainingChange, VBrief, VSuite } from './types'
import { objectives, STATUS_LABEL, type Objective, type Status } from './objectives'

const REPORT = 'https://github.com/CL0908/adb-quantum-challenge/blob/main/docs/phase2/REPORT.md'
const TARGETS: Target[] = ['expected_loss', 'joint_attachment', 'exceedance', 'stop_loss', 'joint_exhaustion']
const T_LABEL: Record<Target, string> = {
  expected_loss: 'Expected loss', joint_attachment: 'Joint attachment', exceedance: 'Pool exceedance',
  stop_loss: 'Stop-loss', joint_exhaustion: 'Joint exhaustion',
}
const T_SHORT: Record<Target, string> = {
  expected_loss: 'Exp. loss', joint_attachment: 'Joint attach.', exceedance: 'Exceed.', stop_loss: 'Stop-loss', joint_exhaustion: 'Joint exh.',
}
const M_LABEL: Record<string, string> = {
  mc: 'Monte Carlo', sobol: 'Sobol QMC', stratified: 'Stratified', importance: 'Importance sampling', smc: 'SMC on twist',
  rdpo_cold: 'RDPO, trained in budget', rdpo_amortised: 'RDPO, policy reused',
}
const SCEN_ORDER = ['adb-base', 'adb-independent', 'adb-common-shock', 'adb-rain-stress', 'adb-rain-cover']

const p1 = (x: number) => `${(x * 100).toFixed(1)}%`
const p2 = (x: number) => `${(x * 100).toFixed(2)}%`
const times = (x: number) => (x >= 10 ? x.toFixed(0) : x >= 2 ? x.toFixed(1) : x.toFixed(2))
/** Percent with one decimal that never rounds a share below 1 up to 100%. */
const share = (x: number) => (x < 1 && x * 100 > 99.95 ? '>99.9%' : p1(x))
const kfmt = (x: number) => (x >= 10000 ? `${(x / 1000).toFixed(0)}k` : x >= 1000 ? `${(x / 1000).toFixed(1)}k` : x.toFixed(0))
const range = (a: number, b: number, f: (x: number) => string) => `${f(a)}–${f(b)}`
const SUP: Record<string, string> = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' }
function pow10(x: number) {
  const e = Math.floor(Math.log10(x) + 1e-9), m = x / 10 ** e
  const sup = String(e).split('').map((ch) => SUP[ch]).join('')
  return `${Math.abs(m - 1) < 1e-6 ? '' : `${m.toFixed(1)}×`}10${sup}`
}

const PILL: Record<Status, string> = { met: 'pill teal', partly: 'pill sand', pending: 'pill flat' }

/** The results files behind a panel. Up to three are listed inline; a longer list folds away behind its count. */
function Sources({ list }: { list: Prov[] }) {
  const items = list.map((p, i) => (
    <span key={p.file}>{i > 0 && ', '}<a className="lnk" href={p.url}>{p.file}</a>{p.date ? ` (${p.date}, ${p.commit})` : ''}</span>
  ))
  if (list.length <= 3) return <p className="p2-src">Source{list.length > 1 ? 's' : ''}: {items}</p>
  return (
    <details className="p2-src">
      <summary>Sources: {list.length} results files</summary>
      <p>{items}</p>
    </details>
  )
}

function Band({ id, q, a, children }: { id: string; q: string; a: ReactNode; children: ReactNode }) {
  return (
    <section className="band" id={id} aria-labelledby={`${id}-h`}>
      <div className="band-h">
        <h2 id={`${id}-h`} className="band-q">{q}</h2>
        <p className="band-a">{a}</p>
      </div>
      {children}
    </section>
  )
}

/* ---------------------------------------------------------------- overview */
function Overview({ items }: { items: Objective[] }) {
  return (
    <section className="p2-ov" aria-label="The four objectives">
      {items.map((k) => (
        <a key={k.id} className="p2-card" href={`#${k.id}`}>
          <span className="p2-obj"><i aria-hidden="true">{k.n}</i>{k.obj}</span>
          <b className="big">{k.big}</b>
          <small>{k.sub}</small>
          <span className={PILL[k.status]}>{STATUS_LABEL[k.status]}</span>
        </a>
      ))}
    </section>
  )
}

/** A bar that pins under the site navigation once the overview cards have scrolled away, so any objective is one tap
 *  away on a long page. The current section is marked as the reader scrolls. */
function SectionBar({ items, after }: { items: Objective[]; after: RefObject<HTMLElement | null> }) {
  const [show, setShow] = useState(false)
  const [cur, setCur] = useState<string | null>(null)
  const row = useRef<HTMLDivElement>(null)
  // on a narrow screen the bar scrolls sideways: keep the current objective in view without moving the page
  useEffect(() => {
    const r = row.current, a = r?.querySelector<HTMLElement>('a[aria-current]')
    if (!r || !a || r.scrollWidth <= r.clientWidth) return
    r.scrollTo({ left: a.offsetLeft - (r.clientWidth - a.offsetWidth) / 2 })
  }, [cur])
  useEffect(() => {
    let raf = 0
    const update = () => {
      raf = 0
      const ov = after.current
      setShow(!!ov && ov.getBoundingClientRect().bottom < 80)
      let at: string | null = null
      for (const k of items) {
        const el = document.getElementById(k.id)
        if (el && el.getBoundingClientRect().top < 180) at = k.id
      }
      // the last section can be too short to reach the line: at the foot of the page it is the current one
      if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 4) at = items[items.length - 1].id
      setCur(at)
    }
    const onScroll = () => { if (!raf) raf = requestAnimationFrame(update) }
    update()
    window.addEventListener('scroll', onScroll, { passive: true })
    window.addEventListener('resize', onScroll)
    return () => { window.removeEventListener('scroll', onScroll); window.removeEventListener('resize', onScroll); cancelAnimationFrame(raf) }
  }, [items, after])
  return (
    <nav className={`p2-bar ${show ? 'on' : ''}`} aria-label="Objectives on this page" aria-hidden={!show} inert={!show}>
      <div className="p2-bar-in" ref={row}>
        {items.map((k) => (
          <a key={k.id} href={`#${k.id}`} aria-current={cur === k.id ? 'location' : undefined}>
            <i className={`st ${k.status}`} title={STATUS_LABEL[k.status]} aria-hidden="true" />
            <span className="n">{k.n}</span><span className="lb">{k.short}</span>
            <span className="jt-sr">, {STATUS_LABEL[k.status].toLowerCase()}</span>
          </a>
        ))}
      </div>
    </nav>
  )
}

/* ---------------------------------------------------------------- M1 */
type Variant = 'cold' | 'amortised'
function Heat({ m1, v }: { m1: M1; v: Variant }) {
  const wrap = useRef<HTMLDivElement>(null)
  const [tip, setTip] = useState<{ c: M1Cell; x: number; y: number } | null>(null)
  const show = (c: M1Cell, el: HTMLElement) => {
    const w = wrap.current!.getBoundingClientRect()
    const r = el.getBoundingClientRect()
    setTip({ c, x: Math.min(Math.max(r.left - w.left + r.width / 2, 155), w.width - 155), y: r.bottom - w.top + 6 })
  }
  const byKey = new Map(m1.cells.map((c) => [`${c.scenario}|${c.target}`, c]))
  const rdKey = v === 'cold' ? 'rdpo_cold' : 'rdpo_amortised'
  return (
    <div className="p2-heat-wrap" ref={wrap} onMouseLeave={() => setTip(null)}>
      <div className="p2-heat" role="table" aria-label={`RDPO (${v === 'cold' ? 'trained in budget' : 'policy reused'}) against the best of the brief’s four methods, by scenario and target`}>
        <div className="hr hh" role="row">
          <span role="columnheader" className="hl">Scenario</span>
          {TARGETS.map((t) => <span role="columnheader" key={t}><span className="full">{T_LABEL[t]}</span><span className="short">{T_SHORT[t]}</span></span>)}
        </div>
        {SCEN_ORDER.map((s) => {
          const row = TARGETS.map((t) => byKey.get(`${s}|${t}`)).filter(Boolean) as M1Cell[]
          if (!row.length) return null
          return (
            <div className="hr" role="row" key={s}>
              <span role="rowheader" className="hl">{row[0].scenario_label}</span>
              {row.map((c) => {
                const r = v === 'cold' ? c.ratio_cold : c.ratio_amortised
                const win = r < 1
                const m = Math.min(Math.abs(Math.log10(r)), 1)
                const style = { '--mix': `${Math.round(10 + 55 * m)}%` } as CSSProperties
                return (
                  <span role="cell" key={c.target}>
                    <button type="button" className={`hc ${win ? 'win' : 'loss'}`} style={style}
                      aria-label={`${c.scenario_label}, ${T_LABEL[c.target]}: RDPO ${win ? `${times(1 / r)} times more accurate` : `${times(r)} times less accurate`} than ${M_LABEL[c.best_brief4]}`}
                      onMouseEnter={(e) => show(c, e.currentTarget)} onFocus={(e) => show(c, e.currentTarget)} onBlur={() => setTip(null)}>
                      <b>{times(win ? 1 / r : r)}×</b>
                      <small>{win ? 'better' : 'worse'}</small>
                    </button>
                  </span>
                )
              })}
            </div>
          )
        })}
      </div>
      {tip && (
        <div className="p2-tip" role="status" style={{ left: tip.x, top: tip.y }}>
          <p className="tt-h">{tip.c.scenario_label} · {T_LABEL[tip.c.target]}</p>
          <ul>
            {[rdKey, 'mc', 'sobol', 'stratified', 'importance', 'smc'].filter((k) => tip.c.rel_rmse[k] != null)
              .sort((a, b) => tip.c.rel_rmse[a] - tip.c.rel_rmse[b]).map((k) => (
                <li key={k} className={k === rdKey ? 'me' : k === tip.c.best_brief4 ? 'best' : ''}>
                  <b>{(tip.c.rel_rmse[k] * 100).toFixed(tip.c.rel_rmse[k] < 0.01 ? 3 : 2)}%</b><span>{M_LABEL[k]}{k === tip.c.best_brief4 ? ' (best of the four)' : ''}</span>
                </li>
              ))}
          </ul>
          <p className="tt-f">Relative RMSE over {tip.c.reps} runs of {tip.c.seconds < 1 ? `${(tip.c.seconds * 1000).toFixed(0)} ms` : `${tip.c.seconds.toFixed(1)} s`} CPU each; RDPO&rsquo;s 95% range held the exact value in {(tip.c.coverage_cold * 100).toFixed(0)}% of them</p>
        </div>
      )}
      <div className="p2-leg" aria-hidden="true">
        <span>RDPO 10× worse</span><i className="grad" /><span>10× better</span>
      </div>
    </div>
  )
}

function M1Band({ m1 }: { m1: M1 }) {
  const [v, setV] = useState<Variant>('cold')
  const c = m1.criterion
  const ba = m1.before_after ?? []
  const bmax = Math.max(...ba.map((r) => Math.max(r.before, r.after)), 1e-9)
  const suites = Object.entries(m1.suites)
  const dn = m1.suites.dense?.summary?.rdpo_cold?.vs_twist
  const allWon = m1.by_target.filter((t) => t.cold === '5/5').map((t) => t.target)
  const noneWon = m1.by_target.filter((t) => t.cold === '0/5').map((t) => t.target)
  const noneBest = [...new Set(m1.cells.filter((x) => noneWon.includes(x.target)).map((x) => x.best_brief4))]
  const lower = (ts: Target[]) => ts.map((t) => T_LABEL[t].toLowerCase()).join(' or ')
  const IN_TEXT: Record<string, string> = { mc: 'plain Monte Carlo', sobol: 'Sobol sampling', stratified: 'stratified sampling', importance: 'importance sampling' }
  const bestOf = (_: Target[]) => noneBest.map((k) => IN_TEXT[k] ?? k).join(' and ')
  const PHRASE: Record<string, string> = { fallback: 'A warm-start fallback', overshoot: 'An overshoot check', both: 'The two training changes together' }
  const bestDense = (m1.variants ?? []).reduce<{ phrase: string; before: number; after: number; within: number } | null>((acc, v) => {
    const sd = v.suites.dense, a = sd?.after.rdpo_cold?.twist, b = sd?.before.rdpo_cold?.twist
    if (!a || !b || (acc && acc.after <= a.median_ratio)) return acc
    return { phrase: PHRASE[v.variant], before: b.median_ratio, after: a.median_ratio, within: a.within_2x }
  }, null)
  return (
    <Band id="m1" q="Does RDPO beat the classical methods at the same computing time?"
      a={<>In <b className="t">{c.cold} of {c.cells}</b> benchmark cells it beats the best of the brief&rsquo;s four methods (milestone {c.required}), with its training charged; {c.amortised} of {c.cells} once a trained policy is reused.{allWon.length > 0 && <> It wins every {lower(allWon)} cell</>}{noneWon.length > 0 && <>{allWon.length > 0 ? ' and' : ' It wins'} no {lower(noneWon)} cell, where {bestOf(noneWon)} {noneBest.length > 1 ? 'are' : 'is'} already accurate</>}.{dn && dn.within_2x < dn.cells && <> On dense dependence graphs it does <b>not</b> keep within 2× of exponential twisting ({dn.within_2x} of {dn.cells} cells): twisting runs far more paths in the same time, and RDPO&rsquo;s training stops short of the target level or overshoots it.{bestDense && <> {bestDense.phrase} narrows the gap from {times(bestDense.before)}× to {times(bestDense.after)}× (median){bestDense.within ? `, with ${bestDense.within} cells within 2×` : ' but closes it in no cell'}.</>}</>}</>}>
      <div className="panel">
        <div className="ph">
          <div>
            <h2>How much more accurate than the best classical method</h2>
            <p className="sub">Each cell: RDPO&rsquo;s error against the best of Monte Carlo, Sobol, stratified and importance sampling, all given the same CPU time (the time RDPO needs at {m1.anchor_paths.toLocaleString('en-US')} paths, training included). Hover or focus a cell for every method.</p>
          </div>
          <Segmented label="RDPO variant" value={v} onChange={setV} options={[{ id: 'cold', label: 'Trained in budget' }, { id: 'amortised', label: 'Policy reused' }]} />
        </div>
        <Heat m1={m1} v={v} />
      </div>
      <div className="duo">
        <div className="panel">
          <h2>Wins by target</h2>
          <p className="sub">Cells won out of five scenarios.</p>
          <ul className="p2-wins">
            {m1.by_target.map((t) => {
              const n = Number((v === 'cold' ? t.cold : t.amortised).split('/')[0])
              return (
                <li key={t.target}>
                  <span className="l">{t.label}</span>
                  <span className="dots" aria-hidden="true">{[0, 1, 2, 3, 4].map((i) => <i key={i} className={i < n ? 'on' : ''} />)}</span>
                  <b>{n} of 5</b>
                </li>
              )
            })}
          </ul>
          {c.cold_before != null && (
            <p className="p2-note">Before the Phase 2 refit rule the same harness gave {c.cold_before} of {c.cells} trained in budget and {c.amortised_before} reused.</p>
          )}
        </div>
        <div className="panel">
          <h2>Joint exhaustion: the refit rule</h2>
          <p className="sub">RDPO trained in budget, relative error before and after the Phase 2 refit rule: keep refitting at the target level until no handful of heavy paths carries the weights. A fit that misses part of the event gives rare large errors.</p>
          <ul className="p2-ba">
            {ba.map((r) => (
              <li key={r.cell}>
                <span className="l">{r.label}</span>
                <span className="bars">
                  <span className="b before" style={{ width: `${(r.before / bmax) * 100}%` }} />
                  <span className="b after" style={{ width: `${(r.after / bmax) * 100}%` }} />
                </span>
                <span className="v"><b>{p2(r.after)}</b><small>was {p2(r.before)}</small></span>
              </li>
            ))}
          </ul>
          <p className="p2-key"><i className="k before" />before<i className="k after" />after</p>
        </div>
      </div>
      <div className="panel">
        <h2>Larger pools and longer budgets</h2>
        <p className="sub">The same harness on dense dependence graphs, growing pool sizes and the regional pools: RDPO against all methods and against exponential twisting, its strongest rival on threshold questions.</p>
        <div className="p2-suites">
          {suites.map(([name, s]) => {
            const cold = s?.summary?.rdpo_cold
            const tw = cold?.vs_twist
            return (
              <div key={name} className="p2-suite">
                <span className="nm">{name === 'dense' ? 'Dense graphs' : name === 'scaling' ? 'Pool size scaling' : 'Regional pools'}</span>
                {s && cold ? (
                  <>
                    <b>{cold.wins_vs_all_baselines} of {cold.cells}</b>
                    <small>cells won by RDPO trained in budget ({s.budget_s === 'auto' ? 'budget: RDPO’s time per cell' : `${s.budget_s} s per cell`}){tw ? `; against twisting its error is ${times(tw.median_ratio >= 1 ? tw.median_ratio : 1 / tw.median_ratio)}× ${tw.median_ratio >= 1 ? 'larger' : 'smaller'} (median), within 2× in ${tw.within_2x} of ${tw.cells}` : ''}{s.twist_paths_per_rdpo_path ? `; twisting runs ${s.twist_paths_per_rdpo_path.toFixed(0)} times as many paths in the same time` : ''}</small>
                  </>
                ) : <small className="run">Running; this card fills in when the suite finishes.</small>}
              </div>
            )
          })}
        </div>
        <Sources list={[...m1.provenance, ...suites.flatMap(([, s]) => (s ? [s.provenance] : []))]} />
      </div>
      {m1.variants && <Changes vs={m1.variants} />}
    </Band>
  )
}

/* ------------------------------------------------- M1: training changes, before / after */
type CRow = { suite: string; m: string; label: string; pick: (b: VBrief) => [number, string] | null; higher: boolean }
const within = (b: VBrief): [number, string] | null => (b.twist ? [b.twist.within_2x, `${b.twist.within_2x} of ${b.twist.cells}`] : null)
const C_ROWS: CRow[] = [
  { suite: 'dense', m: 'rdpo_cold', label: 'Dense graphs: cells within 2× of twisting', pick: within, higher: true },
  { suite: 'dense', m: 'rdpo_cold', label: 'Dense graphs: error against twisting (median)', pick: (b) => (b.twist ? [b.twist.median_ratio, `${times(b.twist.median_ratio)}×`] : null), higher: false },
  { suite: 'dense', m: 'rdpo_amortised', label: 'Dense graphs, policy reused: error against twisting (median)', pick: (b) => (b.twist ? [b.twist.median_ratio, `${times(b.twist.median_ratio)}×`] : null), higher: false },
  { suite: 'scaling', m: 'rdpo_cold', label: 'Pool size scaling: within 2× of twisting', pick: within, higher: true },
  { suite: 'scaling', m: 'rdpo_amortised', label: 'Pool size scaling, policy reused: within 2×', pick: within, higher: true },
  { suite: 'pools', m: 'rdpo_cold', label: 'Regional pools: within 2× of twisting', pick: within, higher: true },
  { suite: 'benchmark', m: 'rdpo_cold', label: 'Benchmark: wins against the brief’s four', pick: (b) => (b.wins_vs_brief4 != null ? [b.wins_vs_brief4, `${b.wins_vs_brief4} of ${b.cells_vs_brief4}`] : null), higher: true },
]
function Changes({ vs }: { vs: TrainingChange[] }) {
  const ready = vs.filter((v) => Object.values(v.suites).some(Boolean))
  const [sel, setSel] = useState<string>(ready.find((v) => v.variant === 'both' && v.suites.dense)?.variant ?? ready.find((v) => v.suites.dense)?.variant ?? '')
  if (!ready.length) return null
  const base = (r: CRow) => ready.map((v) => v.suites[r.suite]).find(Boolean) as VSuite | undefined
  const fired = (v: TrainingChange) => {
    const ss = Object.values(v.suites).filter(Boolean) as VSuite[]
    return { fits: ss.reduce((a, x) => a + x.cold_fits, 0), tripped: ss.reduce((a, x) => a + x.cold_tripped, 0), fb: ss.reduce((a, x) => a + x.cold_fallback, 0) }
  }
  const pq = ready.find((v) => v.per_query)?.per_query?.rdpo_cold
  const dv = ready.find((v) => v.variant === sel)
  const rows = dv?.suites.dense?.rows.filter((r) => r.before != null && r.after != null && r.twist) ?? []
  const ratios = rows.flatMap((r) => [r.before! / r.twist!, r.after! / r.twist!])
  const lo = Math.floor(Math.log10(Math.min(1, ...ratios))), hi = Math.ceil(Math.log10(Math.max(4, ...ratios)))
  const x = (v: number) => `${((Math.log10(v) - lo) / (hi - lo)) * 100}%`
  const ticks = Array.from({ length: hi - lo + 1 }, (_, i) => 10 ** (lo + i))
  return (
    <div className="panel">
      <h2>Two changes to training, before and after</h2>
      <p className="sub">Each change reruns every RDPO column of the suites above with the same budgets and seeds; the classical methods&rsquo; runs are unchanged. Where a changed policy is slower per path, its budget is cut so the time stays equal.</p>
      <ul className="p2-chg">
        {ready.filter((v) => v.variant !== 'both').map((v) => {
          const f = fired(v)
          return (
            <li key={v.variant}>
              <b>{v.label}</b>
              <span>{v.what.charAt(0).toUpperCase() + v.what.slice(1)}.</span>
              <small>{v.variant === 'fallback' ? `Used in ${f.fb} of ${f.fits.toLocaleString('en-US')}` : `Fired in ${f.tripped} of ${f.fits.toLocaleString('en-US')}`} fits trained in budget{v.complete ? '' : ' so far'}.</small>
            </li>
          )
        })}
      </ul>
      <div className="p2-vt">
        <table>
          <thead>
            <tr><th scope="col">RDPO trained in budget unless noted</th><th scope="col">Before</th>{ready.map((v) => <th scope="col" key={v.variant}>{v.label}</th>)}</tr>
          </thead>
          <tbody>
            {C_ROWS.map((r) => {
              const b = base(r)?.before[r.m]
              const bp = b ? r.pick(b) : null
              return (
                <tr key={r.label}>
                  <th scope="row">{r.label}</th>
                  <td>{bp ? bp[1] : '–'}</td>
                  {ready.map((v) => {
                    const a = v.suites[r.suite]?.after[r.m]
                    const ap = a ? r.pick(a) : null
                    const d = ap && bp ? (r.higher ? ap[0] - bp[0] : bp[0] - ap[0]) : 0
                    const rel = ap && bp && !r.higher ? Math.abs(Math.log(ap[0] / bp[0])) > 0.05 : true
                    return <td key={v.variant} className={ap && rel ? (d > 0 ? 'up' : d < 0 ? 'down' : '') : ''}>{ap ? ap[1] : <span className="run">running</span>}</td>
                  })}
                </tr>
              )
            })}
            {pq && (
              <tr>
                <th scope="row">Benchmark at equal paths: wins against the brief&rsquo;s four</th>
                <td>{pq.wins_vs_brief4_before} of {pq.cells}</td>
                {ready.map((v) => {
                  const q = v.per_query?.rdpo_cold
                  const d = q ? q.wins_vs_brief4_after - q.wins_vs_brief4_before : 0
                  return <td key={v.variant} className={q ? (d > 0 ? 'up' : d < 0 ? 'down' : '') : ''}>{q ? `${q.wins_vs_brief4_after} of ${q.cells}` : <span className="run">running</span>}</td>
                })}
              </tr>
            )}
          </tbody>
        </table>
      </div>
      {rows.length > 0 && (
        <>
          <div className="ph p2-dots-h">
            <div>
              <h3>Dense cells, error against twisting at equal time</h3>
              <p className="sub">Hollow: before. Filled: with the change. Left of the dashed line is within 2× of twisting.</p>
            </div>
            <Segmented label="Change" value={sel} onChange={setSel} options={ready.filter((v) => v.suites.dense).map((v) => ({ id: v.variant, label: v.label }))} />
          </div>
          <ul className="p2-dots">
            {rows.map((r) => {
              const b = r.before! / r.twist!, a = r.after! / r.twist!
              const l = Math.min(b, a), h = Math.max(b, a)
              return (
                <li key={r.cell}>
                  <span className="l">{r.cell.replace('-exceedance', ', exceedance').replace('-stop_loss', ', stop-loss')}</span>
                  <span className="trk">
                    <i className="two" style={{ left: x(2) }} />
                    <i className="seg" style={{ left: x(l), width: `calc(${x(h)} - ${x(l)})` }} />
                    <i className="dot before" style={{ left: x(b) }} title={`before: ${times(b)}× twisting's error`} />
                    <i className={`dot after ${a < b ? 'win' : a > b ? 'loss' : ''}`} style={{ left: x(a) }} title={`after: ${times(a)}× twisting's error`} />
                  </span>
                  <span className="v"><b>{times(a)}×</b><small>was {times(b)}×</small></span>
                </li>
              )
            })}
          </ul>
          <div className="p2-dots-ax" aria-hidden="true"><span /><span className="ax">{ticks.map((t) => <i key={t} style={{ left: x(t) }}>{t}×</i>)}</span><span /></div>
        </>
      )}
      <Sources list={ready.flatMap((v) => v.provenance)} />
    </div>
  )
}

/* ---------------------------------------------------------------- M2 */
function IntervalRow({ label, sub, lo, hi, pt, max, accent, fmt, ptFmt }: { label: string; sub?: string; lo?: number; hi?: number; pt?: number; max: number; accent?: boolean; fmt: (x: number) => string; ptFmt?: (x: number) => string }) {
  const x = (v: number) => `${Math.min(v / max, 1) * 100}%`
  return (
    <li className={accent ? 'acc' : ''}>
      <span className="l">{label}{sub && <small>{sub}</small>}</span>
      <span className="trk">
        {lo != null && hi != null && <span className="ci" style={{ left: x(lo), width: `calc(${x(hi)} - ${x(lo)})` }} />}
        {pt != null && <span className={`pt${lo == null ? ' only' : ''}`} style={{ left: x(pt) }} />}
      </span>
      <span className="v"><b>{pt != null ? (ptFmt ?? fmt)(pt) : ''}</b>{lo != null && hi != null && <small>{fmt(lo)}–{fmt(hi)}</small>}</span>
    </li>
  )
}
function Axis({ max, ticks, fmt }: { max: number; ticks: number[]; fmt: (x: number) => string }) {
  return (
    <li className="ax" aria-hidden="true">
      <span className="l" />
      <span className="trk">{ticks.map((t) => <span key={t} style={{ left: `${(t / max) * 100}%` }}>{fmt(t)}</span>)}</span>
      <span className="v" />
    </li>
  )
}

function M2Band({ m2 }: { m2: M2 }) {
  const eq = m2.shares.earthquake, rn = m2.shares.rain, pe = m2.prob_exceed_80m
  const pct0 = (x: number) => `${Math.round(x * 100)}%`
  return (
    <Band id="m2" q="How strongly do the two countries’ disasters move together?"
      a={<>At the level of the bond&rsquo;s triggers, public data put the shared-earthquake share near <b>{p1(eq.trigger.point)}</b> (brief {p1(eq.brief)}) and the shared-rain share near {p1(rn.trigger.point)} (brief {p1(rn.brief)}). That pins the pool&rsquo;s payout probability to <b className="t">{range(pe.primary.ci95[0], pe.primary.ci95[1], p2)}</b>, where any dependence allowed {range(pe.model_free[0], pe.model_free[1], p1)}.</>}>
      <div className="duo">
        <div className="panel">
          <h2>Shared share of triggers, with 95% ranges</h2>
          <p className="sub">Probability that the other country also triggers in a year when one does. Phase 2 measures it at the trigger level: gridded rainfall over each country and earthquakes inside each country&rsquo;s box.</p>
          {[{ k: 'Earthquake', s: eq, sub1: 'coincident loss years' }, { k: 'Rain', s: rn, sub1: 'station pairs' }].map(({ k, s, sub1 }) => (
            <div key={k} className="p2-ivgrp">
              <h3>{k}</h3>
              <ul className="p2-iv">
                <IntervalRow label="Brief" pt={s.brief} max={1} fmt={pct0} ptFmt={p1} />
                <IntervalRow label="Phase 1" sub={sub1} pt={s.phase1.point} lo={s.phase1.ci95[0]} hi={s.phase1.ci95[1]} max={1} fmt={pct0} ptFmt={p1} />
                <IntervalRow label="Phase 2" sub="trigger level" pt={s.trigger.point} lo={s.trigger.ci95[0]} hi={s.trigger.ci95[1]} max={1} fmt={pct0} ptFmt={p1} accent />
                <Axis max={1} ticks={[0, 0.25, 0.5, 0.75, 1]} fmt={pct0} />
              </ul>
            </div>
          ))}
        </div>
        <div className="panel">
          <h2>Pool payout probability, Pr(loss &gt; US$80m)</h2>
          <p className="sub">Per three-year term. The brief&rsquo;s marginals allow anything in the grey range; the trigger data narrow it to the teal one. The rain share stays uncertain, but the pool tail is driven by earthquakes.</p>
          <ul className="p2-iv wide">
            <IntervalRow label="Any dependence" sub="all couplings of the brief’s marginals" lo={pe.model_free[0]} hi={pe.model_free[1]} max={0.1} fmt={p1} />
            <IntervalRow label="Brief" pt={pe.brief} max={0.1} fmt={p2} />
            <IntervalRow label="Trigger data" sub="primary designs, 95%" pt={pe.primary.median} lo={pe.primary.ci95[0]} hi={pe.primary.ci95[1]} max={0.1} fmt={p2} accent />
            <IntervalRow label="Trigger data" sub="widest design variants, 95%" pt={pe.widest_variant.median} lo={pe.widest_variant.ci95[0]} hi={pe.widest_variant.ci95[1]} max={0.1} fmt={p2} />
            <Axis max={0.1} ticks={[0, 0.025, 0.05, 0.075, 0.1]} fmt={p1} />
          </ul>
          <p className="p2-note">Both countries exhausted under the data-constrained law: median {sci(pe.joint_exhaustion_primary.median)} against the brief&rsquo;s {sci(pe.joint_exhaustion_brief)}, which lies inside its 95% range. Public proxies of the triggers, not the calculation agent&rsquo;s definitions: indicative, not a re-pricing.</p>
          <Sources list={m2.provenance} />
        </div>
      </div>
    </Band>
  )
}

/* ---------------------------------------------------------------- M3 */
const PLAT = [{ id: 'mc', label: 'Plain Monte Carlo' }, { id: 'exponential_twisting', label: 'Exponential twisting' }, { id: 'rdpo', label: 'RDPO' }]
function M3Band({ m3 }: { m3: M3 }) {
  const pl = m3.platform, q = m3.quantum, v3 = m3.platform_v030
  const jobOf = (pool: string) => v3?.jobs.find((j) => j.pool === pool)
  const qJob = v3?.jobs.find((j) => j.pool == null)
  const maxRep = Math.max(...q.noise.map((n) => n.max_reported_rel_error))
  return (
    <Band id="m3" q="Does it run on today’s hardware, and what would a quantum computer add?"
      a={<>The solver runs as a QCentroid Platform job in seconds, for the bond and for pools of up to 28 countries. Its quantum stage, emulated, matches the exact values, but RDPO already needs about as few samples as the quantum algorithm needs circuit calls, so <b>no quantum advantage is claimed</b> for this bond.</>}>
      <div className="panel">
        <div className="ph"><div>
          <h2>Re-run on the QCentroid Platform</h2>
          <p className="sub">Job {pl.job}, solver {pl.solver_version}, base case on {pl.seeds} fresh seeds (1/4 vCPU; Python {pl.runtime.python}, numpy {pl.runtime.numpy}, scipy {pl.runtime.scipy}). One run of all three methods took {pl.seconds_one_run.toFixed(1)} s. Details on the <a className="lnk" href="/dashboard/#plat-h">Dashboard</a>.</p>
        </div></div>
        <section className="keyfig plat-k" aria-label="95% ranges that held the exact value">
          {PLAT.map((m) => {
            const c = pl.pooled[m.id]
            return (
              <div key={m.id} className={m.id === 'rdpo' ? 'win' : undefined}>
                <span>{m.label}</span>
                <b>{c.covered} of {c.intervals}</b>
                <small>ranges held the exact value · worst error {(c.max_abs_rel_error * 100).toFixed(c.max_abs_rel_error < 1 ? 1 : 0)}%</small>
              </div>
            )
          })}
        </section>
      </div>
      <div className="panel">
        <h2>Regional pools on the Platform&rsquo;s budget</h2>
        <p className="sub">From solver 0.3.0 the Platform build carries the jointtail library. Each pool answers seven questions in one job; an exact solve that would need more than 150 MB of working memory is sampled instead, with a 95% range. Times are the Platform jobs; peak memory is from a local run with the Platform&rsquo;s library versions, which gave the same answers.</p>
        <div className="tbl p2-reg" role="table" aria-label="Regional pools run by the solver">
          <div className="tr th" role="row"><span role="columnheader">Pool</span><span role="columnheader">Exact answers</span><span role="columnheader">Time on the Platform</span><span role="columnheader">Peak memory</span></div>
          {m3.regional.runs.map((r) => (
            <div className="tr" role="row" key={r.dataset}>
              <span role="cell"><b>{r.pool === 'carec10' ? 'CAREC' : r.pool === 'asia-pacific28' ? 'Asia–Pacific' : r.pool}</b><small>{r.n} countries</small></span>
              <span role="cell" data-l="Exact answers"><b>{r.exact} of {r.questions}</b><small>{r.questions - r.exact > 0 ? `${r.questions - r.exact} sampled with a 95% range` : 'no sampling needed'}</small></span>
              {(() => { const j = jobOf(r.pool); return j
                ? <span role="cell" data-l="Time on the Platform"><b>{j.total_s.toFixed(1)} s</b><small>job {j.job}, limit 120 s · {j.matching === j.fields ? 'same answers as the local run' : `${j.matching} of ${j.fields} answers as local`}</small></span>
                : <span role="cell" data-l="Time (local)"><b>{r.wall_s.toFixed(1)} s</b><small>local run, limit 120 s</small></span> })()}
              <span role="cell" data-l="Peak memory"><b>{r.peak_rss_mb.toFixed(0)} MB</b><small>limit 512 MB</small></span>
            </div>
          ))}
        </div>
      </div>
      <div className="panel">
        <h2>Guarded quantum stage, emulated</h2>
        <p className="sub">Every job also runs the quantum estimation stage of the method on a CPU emulation (no quantum hardware): the bond&rsquo;s three-year law loaded in a tilted form, amplitude estimation to ±{(q.eps_rel * 100).toFixed(0)}%, and a guard that returns RDPO&rsquo;s answer when the quantum range disagrees. Without noise it covered the exact value in {q.ideal_covered} of {q.cases} cases (worst error {p2(q.ideal_max_rel_error)}).</p>
        <div className="tbl p2-q" role="table" aria-label="Classical samples per quantum circuit call at the same accuracy">
          <div className="tr th" role="row"><span role="columnheader">Target</span><span role="columnheader">Plain Monte Carlo samples per call</span><span role="columnheader">RDPO samples per call</span><span role="columnheader">Loading gain from tilting</span></div>
          {q.per_target.map((t) => (
            <div className="tr" role="row" key={t.target}>
              <span role="cell"><b>{t.label}</b></span>
              <span role="cell" data-l="Plain MC samples per call"><b>{range(t.mc_ratio[0], t.mc_ratio[1], kfmt)}</b><small>the quadratic speed-up</small></span>
              <span role="cell" data-l="RDPO samples per call" className={t.ratio[1] < 1 ? 'c-v loss' : 'c-v'}><b>{range(t.ratio[0], t.ratio[1], (x) => x.toFixed(x < 1 ? 2 : 1))}</b><small>{t.ratio[1] < 1 ? 'RDPO needs fewer samples than calls' : 'a few times fewer calls'}</small></span>
              <span role="cell" data-l="Loading gain"><b>{range(t.gain[0], t.gain[1], (x) => `${x.toFixed(x < 10 ? 1 : 0)}×`)}</b><small>{t.gain[1] < 1.5 ? 'tilting barely helps here' : 'larger encoded amplitude'}</small></span>
            </div>
          ))}
        </div>
        <div className="p2-qf">
          <div>
            <span className="jt-label">To break even with RDPO</span>
            <p>One circuit call would have to take <b>{range(q.break_even_us[0], q.break_even_us[1], (x) => x.toFixed(0))} µs</b> (RDPO on one desktop core){q.ft_seconds_per_call != null && <>; the Phase 1 fault-tolerant estimate is <b>{q.ft_seconds_per_call.toFixed(2)} s</b> per call ({q.ft_logical_qubits} logical qubits, {q.ft_toffoli_per_A} Toffoli gates, about {q.ft_physical_qubits?.toLocaleString('en-US')} physical qubits)</>}.</p>
          </div>
          <div>
            <span className="jt-label">Guard under two-qubit gate noise</span>
            <ul className="p2-noise">
              {q.noise.map((n) => (
                <li key={n.p2}>
                  <span className="l">{n.p2 === 0 ? 'No noise' : `error ${pow10(n.p2)}`}</span>
                  <span className="trk"><span style={{ width: `${(n.accepted / n.cases) * 100}%` }} /></span>
                  <b>{n.accepted} of {n.cases}</b>
                </li>
              ))}
            </ul>
            <small className="p2-note">quantum answers accepted; the rest fall back to RDPO, so every reported value stays within {p1(maxRep)} of the exact one.</small>
          </div>
        </div>
        {v3 && qJob && <p className="p2-note">On the Platform, job {qJob.job} (solver {v3.solver_version}) ran the base case with this stage in {qJob.total_s.toFixed(1)} s and reproduced {qJob.matching === qJob.fields ? 'every one' : `${qJob.matching}`} of its {qJob.fields} quantum fields. RDPO is about {v3.rdpo_slowdown.toFixed(1)} times slower per path on the Platform&rsquo;s 1/4 vCPU, so there the break-even is {range(v3.break_even_us[0], v3.break_even_us[1], (x) => x.toFixed(0))} µs per call: the conclusion does not change.</p>}
        <p className="p2-note">{m3.gpu_run ? 'A GPU run is recorded in the benchmark files.' : 'No GPU was available to the team in this phase: the jax backend has been run on CPU only, so its GPU path is untested.'}</p>
        <Sources list={[pl.provenance, m3.regional.provenance, q.provenance, ...(v3 ? v3.jobs.map((j) => j.provenance) : []), ...(q.ft_source ? [q.ft_source] : [])]} />
      </div>
    </Band>
  )
}

/* ---------------------------------------------------------------- M4 */
function M4Band({ m4 }: { m4: M4 }) {
  const { q1, q2, q3 } = m4
  const ex = q2.exceedance.map((r) => r.value), pl = q2.pooled_80m.map((r) => r.value)
  const c99 = q1.capital['0.99']
  return (
    <Band id="m4" q="Can a risk team get ADB’s decisions out of it?"
      a={<>Three questions, answered end to end in {m4.runtime_s.toFixed(0)} s by one command, <code>{m4.command}</code>; {m4.all_exact ? 'every number is exact' : 'some numbers are sampled'}.</>}>
      <div className="p2-q4">
        <article className="panel">
          <span className="jt-eyebrow exact">Pooling · CAREC, {q1.countries.length} countries</span>
          <h2>{q1.question}</h2>
          <ul className="p2-lim">
            {q1.limits.map((x) => (
              <li key={x.limit}>
                <span className="l">{usd(x.limit)}</span>
                <span className="trk"><span style={{ width: `${x.share * 100}%` }} /></span>
                <b>{share(x.share)}</b>
              </li>
            ))}
          </ul>
          <p className="p2-note">Share of expected claims a shared limit pays, against {usd(q1.separate_total)} of separate covers. For 99% reliability the pool needs {usd(c99.dependent)}; {usd(c99.independent)} if the countries were independent.</p>
        </article>
        <article className="panel">
          <span className="jt-eyebrow joint">Pricing · Kyrgyz–Tajik bond</span>
          <h2>{q2.question}</h2>
          <dl className="p2-dl">
            <div><dt>Pr(loss &gt; US$80m) over plausible dependence</dt><dd>{range(Math.min(...ex), Math.max(...ex), p2)}</dd></div>
            <div><dt>Over every dependence</dt><dd>{range(q2.model_free[0], q2.model_free[1], p1)}</dd></div>
            <div><dt>Payouts a shared US$80m limit keeps</dt><dd>{range(Math.min(...pl), Math.max(...pl), share)}</dd></div>
            {q2.spreads.map((s) => <div key={s.country}><dt>Indicative spread, {s.country} note</dt><dd>{p2(s.spread)}</dd></div>)}
          </dl>
          <p className="p2-note">Spreads use the issued notes&rsquo; risk margin, {q2.risk_margin_multiple.toFixed(2)}× expected loss.</p>
        </article>
        <article className="panel">
          <span className="jt-eyebrow">Contingency · {q3.countries.length}-country event table</span>
          <h2>{q3.question}</h2>
          <dl className="p2-dl">
            <div><dt>At least two countries draw in the same term</dt><dd>{prob(q3.prob_two_or_more)}</dd></div>
            <div><dt>Draws exceed the {usd(q3.facility)} facility</dt><dd>{prob(q3.prob_gap)}</dd></div>
            <div><dt>99% liquidity gap</dt><dd>{usd(q3.gap_p99)}</dd></div>
            <div><dt>Drivers of the joint tail</dt><dd>{q3.drivers.map((x) => `${x.country} ${p1(x.share)}`).join(', ')}</dd></div>
          </dl>
          <p className="p2-note">A country draws when its loss reaches {usd(q3.trigger)}. Earthquakes make {p1(q3.earthquake_share)} of the tail. The event table is an illustrative public-data set, not a vendor model.</p>
        </article>
      </div>
      <div className="panel"><Sources list={m4.provenance} /></div>
    </Band>
  )
}

/* ---------------------------------------------------------------- page */
export default function Phase2() {
  const [d, setD] = useState<Phase2Data | null>(null)
  const [err, setErr] = useState(false)
  const ov = useRef<HTMLDivElement>(null)
  // links from other pages land on a section (/phase2/#m3), which exists only once the data has arrived
  useEffect(() => {
    if (!d || !location.hash) return
    const el = document.getElementById(decodeURIComponent(location.hash.slice(1)))
    if (el) requestAnimationFrame(() => el.scrollIntoView({ behavior: 'auto' }))
  }, [d])
  useEffect(() => {
    fetch('/data/phase2.json').then((r) => (r.ok ? r.json() : Promise.reject(new Error('phase2.json')))).then(setD).catch(() => setErr(true))
  }, [])
  if (err) return <><SiteNav theme="light" current="phase2" /><div className="shell state">The data file could not be loaded. Reload the page.</div></>
  if (!d) return <><SiteNav theme="light" current="phase2" /><div className="shell state" aria-busy="true">Loading Phase 2 results</div></>
  const items = objectives(d)
  return (
    <>
      <SiteNav theme="light" current="phase2" />
      <SectionBar items={items} after={ov} />
      <main className="page p2" id="top">
        <div className="shell">
          <header className="topbar">
            <div className="tb-l">
              <h1>Phase 2 <em className="jt-serif">progress</em></h1>
              <span className="note">Deep Development, against the organisers&rsquo; four objectives. Every number is read from the results files in the repository.</span>
            </div>
            <div className="tb-r">
              {d.asof.date && <span className="asof">Data as of <b>{d.asof.date}</b>{d.asof.commit && <> · <code>{d.asof.commit}</code></>}</span>}
              <a className="pillbtn" href={REPORT}>Written report</a>
            </div>
          </header>
          <div ref={ov}><Overview items={items} /></div>
          <M1Band m1={d.m1} />
          <M2Band m2={d.m2} />
          <M3Band m3={d.m3} />
          <M4Band m4={d.m4} />
        </div>
      </main>
    </>
  )
}

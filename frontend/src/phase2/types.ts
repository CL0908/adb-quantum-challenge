// Shape of public/data/phase2.json (written by src/viz/export_phase2_data.py).
export type Target = 'expected_loss' | 'joint_attachment' | 'exceedance' | 'stop_loss' | 'joint_exhaustion'
export interface Prov { file: string; url: string; commit: string; date: string | null }
export interface Interval { point: number; ci95: [number, number] }
export interface Range { median: number; ci95: [number, number]; min: number; max: number }

export interface M1Cell {
  scenario: string; scenario_label: string; target: Target
  rel_rmse: Record<string, number>; best_brief4: string; ratio_cold: number; ratio_amortised: number
  seconds: number; coverage_cold: number; reps: number
}
export interface VsTwist { cells: number; wins_ratio_lt_1: number; within_2x: number; median_ratio: number; worst_ratio: number }
export interface SuiteVariant { cells: number; wins_vs_all_baselines: number; vs_twist?: VsTwist }
export interface Suite { provenance: Prov; budget_s: string; cells: number; summary: Record<string, SuiteVariant>; exceedance_range?: [number, number] | null; twist_paths_per_rdpo_path?: number | null }
export interface VBrief { cells: number; wins_vs_brief4: number | null; cells_vs_brief4: number | null; wins_vs_all: number; twist: { median_ratio: number; within_2x: number; cells: number } | null }
export interface VSuite {
  cells: number; before: Record<string, VBrief | null>; after: Record<string, VBrief | null>
  cold_fits: number; cold_tripped: number; cold_fallback: number; budget_cut: number; cold_better: number; cold_worse: number
  rows: { cell: string; before: number | null; after: number | null; twist: number | null }[]
}
export interface TrainingChange {
  variant: 'fallback' | 'overshoot' | 'both'; label: string; what: string; suites: Record<string, VSuite | null>
  per_query: Record<string, { wins_vs_brief4_before: number; wins_vs_brief4_after: number; cells: number }> | null
  fit_seconds: { problem: string; before: number; after: number; acted: boolean | null }[] | null; complete: boolean; provenance: Prov[]
}
export interface M1 {
  provenance: Prov[]; machine: { cpu: string }; reps: number; anchor_paths: number
  criterion: { cells: number; required: number; cold: number; amortised: number; cold_time_normalised: number | null; cold_before: number | null; amortised_before: number | null }
  by_target: { target: Target; label: string; cold: string; amortised: string }[]
  vs_twist_cold: VsTwist; vs_twist_amortised: VsTwist
  cells: M1Cell[]
  before_after?: { cell: string; label: string; before: number; after: number }[]
  suites: Record<string, Suite | null>
  variants?: TrainingChange[]
}

export interface M2 {
  provenance: Prov[]
  shares: {
    earthquake: { brief: number; phase1: Interval; trigger: Interval & { design: string }; ground_motion: Interval }
    rain: { brief: number; phase1: Interval; trigger: Interval & { config: string } }
  }
  prob_exceed_80m: { brief: number; model_free: [number, number]; primary: Range; widest_variant: Range & { key: string }; joint_exhaustion_primary: Range; joint_exhaustion_brief: number }
}

export interface PlatPooled { covered: number; intervals: number; coverage: number; coverage_ci95: [number, number]; max_abs_rel_error: number }
export interface QTarget { target: Target; label: string; ratio: [number, number]; mc_ratio: [number, number]; gain: [number, number]; a_calls: [number, number] }
export interface M3 {
  platform: { job: number; provenance: Prov; solver_version: string; runtime: { python: string; numpy: string; scipy: string }; seeds: number; seconds_one_run: number; pooled: Record<string, PlatPooled> }
  quantum: {
    provenance: Prov; eps_rel: number; ideal_covered: number; cases: number; ideal_max_rel_error: number
    per_target: QTarget[]; break_even_us: [number, number]
    noise: { p2: number; accepted: number; cases: number; max_reported_rel_error: number }[]
    ft_seconds_per_call?: number; ft_logical_qubits?: number; ft_toffoli_per_A?: number; ft_physical_qubits?: number; ft_source?: Prov
  }
  regional: {
    provenance: Prov
    runs: { dataset: string; pool: string; n: number; wall_s: number; peak_rss_mb: number; questions: number; exact: number
      answers: { type: string; method: string; exact: boolean; value: number | null; ci95: [number, number] | null; seconds: number }[] }[]
  }
  platform_v030: PlatformV030 | null
  accelerator_runs: { file: string; device: string | null }[]; gpu_run: boolean
}
export interface PlatformJob { job: number; what: string; pool?: string; n?: number; provenance: Prov; total_s: number; quantum_s?: number
  questions?: number; exact?: number; skipped?: number; fields: number; matching: number }
export interface PlatformV030 { solver_version: string; git_commit: string; runtime: { python: string; numpy: string; scipy: string }
  jobs: PlatformJob[]; break_even_us: [number, number]; rdpo_slowdown: number }

export interface M4 {
  provenance: Prov[]; command: string; all_exact: boolean; runtime_s: number; methods_used: string[]
  q1: { question: string; countries: string[]; separate_total: number; expected_loss: number
    limits: { limit: number; share: number; prob_exceed: number }[]; capital: Record<string, { dependent: number; independent: number }> }
  q2: { question: string; exceedance: { eq_share: number; rain_share: number; value: number }[]; pooled_80m: { eq_share: number; rain_share: number; value: number }[]
    model_free: [number, number]; spreads: { country: string; el_rate: number; spread: number }[]; risk_margin_multiple: number }
  q3: { question: string; countries: string[]; events: number; note: string; facility: number; trigger: number; prob_two_or_more: number
    prob_gap: number; expected_gap: number; gap_p99: number; drivers: { country: string; share: number }[]; earthquake_share: number }
}

export interface Phase2Data { asof: { date: string | null; commit: string | null }; m1: M1; m2: M2; m3: M3; m4: M4 }

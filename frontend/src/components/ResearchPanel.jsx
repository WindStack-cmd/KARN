import { useCallback, useEffect, useMemo, useState } from 'react'
import { AlertTriangle } from 'lucide-react'
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { api } from '../lib/api'

const nf = new Intl.NumberFormat('en-US')
const fmt = (val, d = 3) => (val === null || val === undefined || Number.isNaN(Number(val))) ? '—' : Number(val).toFixed(d)
const fmtSci = (val) => (val === null || val === undefined || Number.isNaN(Number(val))) ? '—' : Number(val).toExponential(2)
const fmtCI = (ci, d = 3) => {
  if (!ci || ci.ci_low === null || ci.ci_low === undefined) return '—'
  return `[${Number(ci.ci_low).toFixed(d)}, ${Number(ci.ci_high).toFixed(d)}]`
}
const fmtPct = (val) => (val === null || val === undefined || Number.isNaN(Number(val))) ? '—' : `${(Number(val) * 100).toFixed(1)}%`
const darkTooltip = {
  contentStyle: { backgroundColor: '#0f1b2d', border: '1px solid #355174', borderRadius: 6, color: '#eaf1ff' },
  labelStyle: { color: '#9ed0ff', fontWeight: 600 },
  itemStyle: { color: '#eaf1ff' },
}

function NotAvailable({ title, reason }) {
  return (
    <section className="card">
      <div className="card-title">{title}</div>
      <p className="muted">Status: <b>Not run / skipped</b> — {reason || 'artifact missing'}</p>
    </section>
  )
}

function perClassAccuracySummary(evalObj) {
  const labels = evalObj?.confusion_labels || []
  const matrix = evalObj?.confusion_matrix || []
  return labels.map((cls, i) => {
    const row = matrix[i] || []
    const total = row.reduce((acc, x) => acc + Number(x || 0), 0)
    const correct = Number(row[i] || 0)
    return {
      cls,
      correct,
      total,
      acc: total > 0 ? correct / total : null,
    }
  })
}

export default function ResearchPanel() {
  const [payload, setPayload] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [tick, setTick] = useState(0)

  const reload = useCallback(() => {
    setLoading(true)
    setError('')
    setTick((n) => n + 1)
  }, [])

  useEffect(() => {
    let active = true
    api.get('/experiments/summary')
      .then((res) => {
        if (active) {
          setPayload(res.data)
          setLoading(false)
        }
      })
      .catch((e) => {
        if (active) {
          setError(e.response?.data?.detail || e.message || 'Unable to load /api/experiments/summary')
          setLoading(false)
        }
      })
    return () => { active = false }
  }, [tick])

  const arts = payload?.artifacts || {}
  const fv2 = arts.forecast_v2?.available ? arts.forecast_v2.data : null
  const onset = arts.onset_forecast?.available ? arts.onset_forecast.data : null
  const onsetCirc = arts.onset_circularity_audit?.available ? arts.onset_circularity_audit.data : null
  const nowcast = arts.nowcast_event_eval?.available ? arts.nowcast_event_eval.data : null
  const calib = arts.solexs_goes_calibration?.available ? arts.solexs_goes_calibration.data : null

  const reliabilityData = useMemo(() => {
    const bins = onset?.parquet_test_evaluation?.slices?.all_windows?.hgb_classifier?.metrics?.reliability_bins || []
    const lrBins = onset?.parquet_test_evaluation?.slices?.all_windows?.logreg_balanced?.metrics?.reliability_bins || []
    return bins.map((b, i) => ({
      bin: `${b.bin_low.toFixed(1)}–${b.bin_high.toFixed(1)}`,
      hgb_pred: b.mean_pred_prob,
      hgb_obs: b.observed_freq,
      lr_pred: lrBins[i]?.mean_pred_prob ?? null,
      lr_obs: lrBins[i]?.observed_freq ?? null,
    }))
  }, [onset])

  const scatterSplit = useMemo(() => {
    const pts = calib?.scatter_points || []
    return {
      fit: pts.filter((p) => p.split === 'fit'),
      test: pts.filter((p) => p.split === 'test'),
    }
  }, [calib])

  if (loading) {
    return <div className="empty">Loading read-only experimental results from <code>/api/experiments/summary</code>…</div>
  }
  if (error) {
    return (
      <div className="empty">
        <AlertTriangle size={28} />
        <div>{error}</div>
        <button type="button" className="action-btn primary" onClick={reload}>Retry</button>
      </div>
    )
  }

  const forecastModels = [
    ['persistence', 'Persistence (y(t))'],
    ['ridge_baseline', 'Current Ridge (deployed default)'],
    ['ridge_log1p', 'v2a: Ridge on log1p(counts)'],
    ['ridge_eng_logdelta', 'v2b: Ridge+Eng (log-delta, val winner)'],
    ['hgb_eng_logdelta', 'v2b: HGB+Eng (log-delta)'],
    ['mlp_eng_logdelta', 'v2c: Torch MLP+Eng (stretch)'],
  ]

  const renderForecastRows = (evalObj) => {
    if (!evalObj) return null
    return forecastModels.map(([key, label]) => {
      const ov = evalObj.overall?.metrics?.[key]
      const qu = evalObj.quiet?.metrics?.[key]
      const fl = evalObj.flare_active?.metrics?.[key]
      const on = evalObj.onset?.metrics?.[key]
      const ciFl = evalObj.flare_active?.mae_diff_ci_vs_baselines?.[`${key}_minus_ridge_baseline`]
      return (
        <tr key={key}>
          <td><b>{label}</b></td>
          <td>{fmt(ov?.mae, 2)} / {fmt(ov?.rmse, 2)} / {fmt(ov?.r2, 3)}</td>
          <td>{fmt(qu?.mae, 2)}</td>
          <td>{fmt(fl?.mae, 2)} {ciFl ? <small className="muted">(ΔRidge {fmt(ciFl.point, 2)} {fmtCI(ciFl, 2)})</small> : ''}</td>
          <td>{fmt(on?.mae, 2)} ({on?.count ?? '—'}w)</td>
        </tr>
      )
    })
  }

  const qSlice = onset?.parquet_test_evaluation?.slices?.quiet_now_only
  const allSlice = onset?.parquet_test_evaluation?.slices?.all_windows
  const qLr = qSlice?.logreg_balanced
  const qHgb = qSlice?.hgb_classifier
  const allLr = allSlice?.logreg_balanced
  const allHgb = allSlice?.hgb_classifier
  const allPers = allSlice?.persistence_rule

  const totalCalAll = calib?.matching_summary?.total_matched_events || 0
  const calAllC = calib?.matching_summary?.counts_by_class_all?.C || 0
  const majorityAllRate = totalCalAll > 0 ? calAllC / totalCalAll : null
  const holdoutTotal = calib?.chronological_split?.holdout_test_ols?.n || 0
  const holdoutC = calib?.matching_summary?.counts_by_class_test?.C || 0
  const majorityHoldoutRate = holdoutTotal > 0 ? holdoutC / holdoutTotal : null

  return (
    <div className="research-panel">
      <div className="science-note" style={{ borderColor: '#8d642e', background: '#281f13', color: '#ffdf9e' }}>
        <AlertTriangle size={20} style={{ flexShrink: 0 }} />
        <span>
          <b>EXPERIMENTAL · SMALL-SAMPLE · NOT PRODUCTION:</b> {payload?.warning} Default API predictions and the deployed Ridge forecaster remain completely isolated and unchanged.
        </span>
      </div>

      {/* Phase 1: Current vs v2 Count-Rate Forecast */}
      {!fv2 ? (
        <NotAvailable title="Phase 1: Current vs. Forecast v2 (120s Count Rate)" reason={arts.forecast_v2?.reason} />
      ) : (
        <section className="card">
          <div className="card-title">
            Phase 1: Current vs. Forecast v2 (120s Count Rate) —{' '}
            <b style={{ color: fv2.gate_a?.passed ? '#69d8ad' : '#ff977e' }}>
              {fv2.gate_a?.passed ? 'Promotion criteria met' : 'Promotion criteria not met, baseline Ridge retained'}
            </b>
          </div>
          <p className="muted">
            Validation winner: <code>{fv2.hyperparameter_selection_val_only?.best_v2_selected_on_val}</code>.
            Promotion required beating both Persistence and Current Ridge on flare-active windows in both test sets without exceeding +{fmt(fv2.gate_a?.max_overall_mae_degradation_pct ?? 2, 0)}% overall MAE.{' '}
            <code>ridge_log1p</code> improved overall MAE over Current Ridge on both test sets (
            {fmt(fv2.parquet_test_evaluation?.overall?.metrics?.ridge_log1p?.mae, 2)} vs {fmt(fv2.parquet_test_evaluation?.overall?.metrics?.ridge_baseline?.mae, 2)};{' '}
            {fmt(fv2.paired_fits_test_evaluation?.overall?.metrics?.ridge_log1p?.mae, 2)} vs {fmt(fv2.paired_fits_test_evaluation?.overall?.metrics?.ridge_baseline?.mae, 2)}),
            but Persistence remained slightly lower-error on Paired FITS flare-active (
            {fmt(fv2.paired_fits_test_evaluation?.flare_active?.metrics?.persistence?.mae, 2)} vs {fmt(fv2.paired_fits_test_evaluation?.flare_active?.metrics?.ridge_log1p?.mae, 2)}).
          </p>
          <h4>Parquet Test ({fv2.splits?.parquet_chronological?.test?.join(', ')})</h4>
          <div className="table-wrap">
            <table className="metrics-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Overall MAE / RMSE / R²</th>
                  <th>Quiet MAE</th>
                  <th>Flare-Active MAE (Δ vs Current Ridge)</th>
                  <th>Onset MAE (n)</th>
                </tr>
              </thead>
              <tbody>{renderForecastRows(fv2.parquet_test_evaluation)}</tbody>
            </table>
          </div>
          <h4 style={{ marginTop: 16 }}>Paired FITS Out-of-Time Test ({fv2.splits?.paired_fits_out_of_time?.join(', ')})</h4>
          <p className="muted">{fv2.bootstrap_note}</p>
          <div className="table-wrap">
            <table className="metrics-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Overall MAE / RMSE / R²</th>
                  <th>Quiet MAE</th>
                  <th>Flare-Active MAE (Δ vs Current Ridge)</th>
                  <th>Onset MAE (n)</th>
                </tr>
              </thead>
              <tbody>{renderForecastRows(fv2.paired_fits_test_evaluation)}</tbody>
            </table>
          </div>
        </section>
      )}

      {/* Phase 2: Flare-ONSET Probabilistic Forecast */}
      {!onset ? (
        <NotAvailable title="Phase 2: Probabilistic 120s Flare-ONSET Forecast" reason={arts.onset_forecast?.reason} />
      ) : (
        <section className="card">
          <div className="card-title">
            Phase 2: Probabilistic Flare-ONSET Forecast (120s) — Gate B:{' '}
            <b style={{ color: onset.gate_b?.passed ? '#69d8ad' : '#ff977e' }}>
              {onset.gate_b?.passed ? 'PASSED (research UI only; high FAR)' : 'Criteria not met'}
            </b>
          </div>
          <div className="metrics-grid cols-4" style={{ marginBottom: 14 }}>
            <div className="metric good">
              <span>Headline: Pre-Onset Quiet TSS</span>
              <strong>{fmt(qLr?.metrics?.tss, 3)} / {fmt(qHgb?.metrics?.tss, 3)}</strong>
              <small>LogReg CI {fmtCI(qLr?.bootstrap_cis?.tss_ci, 3)} · HGB CI {fmtCI(qHgb?.bootstrap_cis?.tss_ci, 3)} (vs Pers 0.000)</small>
            </div>
            <div className="metric warn">
              <span>Pre-Onset Quiet FAR</span>
              <strong>{fmt(qLr?.metrics?.far_ratio, 3)} / {fmt(qHgb?.metrics?.far_ratio, 3)}</strong>
              <small>LogReg BSS {fmt(qLr?.metrics?.bss, 3)} · HGB BSS {fmt(qHgb?.metrics?.bss, 3)}</small>
            </div>
            <div className="metric">
              <span>Pre-Onset Quiet Base Rate</span>
              <strong>{fmtPct(qHgb?.metrics?.observed_rate)}</strong>
              <small>{nf.format(qHgb?.metrics?.positives || 0)} / {nf.format(qHgb?.metrics?.total || 0)} quiet windows</small>
            </div>
            <div className="metric">
              <span>Parquet Test Episodes</span>
              <strong>{onset.parquet_test_evaluation?.episodes ?? '—'}</strong>
              <small>{onset.splits?.parquet_chronological?.test?.length ?? 4} unseen test days</small>
            </div>
          </div>
          <div className="science-note warn-banner" style={{ marginBottom: 14 }}>
            <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
            <span>
              <b>Preliminary:</b> the label rule and the features share the same trailing 900 s baseline, so part of this skill is near-onset detection rather than early warning. False-alarm ratio <b>{fmt(qHgb?.metrics?.far_ratio, 3)}</b> (HGB; <b>{fmt(qLr?.metrics?.far_ratio, 3)}</b> LogReg) means about <b>{fmtPct(qHgb?.metrics?.precision)}</b> (HGB; <b>{fmtPct(qLr?.metrics?.precision)}</b> LogReg) of alerts were correct; <b>{onset.parquet_test_evaluation?.episodes ?? '—'}</b> episodes.
              {onsetCirc ? (
                <> Circularity audit: <b>{nf.format(onsetCirc.positives_already_above_threshold_at_t)}/{nf.format(onsetCirc.quiet_now_only_positive_windows)}</b> ({fmtPct(onsetCirc.positives_already_above_threshold_fraction)}) pre-onset positives already exceed the causal threshold at <i>t</i> (&lt;30 s streak; <b>{nf.format(onsetCirc.positives_above_threshold_within_30s_of_t)}/{nf.format(onsetCirc.quiet_now_only_positive_windows)}</b>, {fmtPct(onsetCirc.positives_within_30s_fraction)} reach threshold within 30 s of <i>t</i>).</>
              ) : null}
            </span>
          </div>
          <p className="muted">
            <b>Event rule:</b> {onset.event_rule?.description}
          </p>
          <p className="muted">
            <b>All-windows secondary result:</b> All-windows TSS ({fmt(allLr?.metrics?.tss, 3)} LogReg {fmtCI(allLr?.bootstrap_cis?.tss_ci, 3)}, {fmt(allHgb?.metrics?.tss, 3)} HGB) is secondary because it includes windows during already-ongoing flares (where the persistence rule alone scores TSS {fmt(allPers?.metrics?.tss, 3)}). Note: both the onset rule and causal features reference the trailing 900s quiet baseline (see <code>docs/VIVA_QA.md</code>).
          </p>
          <div className="table-wrap">
            <table className="metrics-table">
              <thead>
                <tr>
                  <th>Dataset / Slice</th>
                  <th>Model</th>
                  <th>TSS [95% Day-CI]</th>
                  <th>HSS</th>
                  <th>POD / POFD / FAR</th>
                  <th>Brier / BSS</th>
                </tr>
              </thead>
              <tbody>
                {[
                  [`Parquet Test — Pre-Onset Quiet (HEADLINE, ${onset.parquet_test_evaluation?.episodes ?? 20} ep.)`, onset.parquet_test_evaluation?.slices?.quiet_now_only],
                  [`Parquet Test — All Windows (Secondary, ${onset.parquet_test_evaluation?.episodes ?? 20} ep.)`, onset.parquet_test_evaluation?.slices?.all_windows],
                  ['Paired FITS — All Windows (0 sust. ep.)', onset.paired_fits_test_evaluation?.slices?.all_windows],
                ].flatMap(([sliceLabel, sliceObj]) => (
                  ['persistence_rule', 'climatology', 'logreg_balanced', 'hgb_classifier'].map((mKey) => {
                    const entry = sliceObj?.[mKey]
                    const m = entry?.metrics
                    const ci = entry?.bootstrap_cis
                    return (
                      <tr key={`${sliceLabel}-${mKey}`}>
                        <td>{sliceLabel}</td>
                        <td><b>{mKey}</b></td>
                        <td>{fmt(m?.tss, 3)} {fmtCI(ci?.tss_ci, 3)}</td>
                        <td>{fmt(m?.hss, 3)}</td>
                        <td>{fmt(m?.pod, 3)} / {fmt(m?.pofd, 4)} / {fmt(m?.far_ratio, 3)}</td>
                        <td>{fmt(m?.brier, 5)} / {fmt(m?.bss, 3)}</td>
                      </tr>
                    )
                  })
                ))}
              </tbody>
            </table>
          </div>
          {reliabilityData.length > 0 && (
            <div style={{ marginTop: 18 }}>
              <div className="card-title">Parquet Test Reliability Bins (Prior-Adjusted Probabilities)</div>
              <ResponsiveContainer width="100%" height={240}>
                <LineChart data={reliabilityData} margin={{ top: 10, right: 24, left: 6, bottom: 5 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#233044" />
                  <XAxis dataKey="bin" />
                  <YAxis domain={[0, 1]} />
                  <Tooltip {...darkTooltip} />
                  <Legend />
                  <Line dataKey="hgb_pred" name="HGB mean pred prob" stroke="#7fc5ff" strokeDasharray="3 3" />
                  <Line dataKey="hgb_obs" name="HGB observed freq" stroke="#69d8ad" strokeWidth={2} />
                  <Line dataKey="lr_obs" name="LogReg observed freq" stroke="#ffd06b" strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
          <ul className="muted" style={{ marginTop: 12 }}>
            {(onset.limitations || []).map((lim, i) => <li key={i}>{lim}</li>)}
          </ul>
        </section>
      )}

      {/* Phase 3: Nowcaster Evaluation */}
      {!nowcast ? (
        <NotAvailable title="Phase 3: Causal Nowcaster Event Evaluation" reason={arts.nowcast_event_eval?.reason} />
      ) : (
        <section className="card">
          <div className="card-title">Phase 3: Causal Nowcaster Event Evaluation (No Threshold Changes)</div>
          <p className="muted">
            <b>Independence status:</b> Paired FITS (3a) is <b>NOT INDEPENDENT</b> (thresholds defined when those 2 days were dev data); 25-day Parquet SoLEXS (3b) is <b>INDEPENDENT / DATE-DISJOINT</b> vs official NOAA NCEI 2025 C/M/X report (+/-300s matching bins).
          </p>
          <div className="table-wrap">
            <table className="metrics-table">
              <thead>
                <tr>
                  <th>Benchmark</th>
                  <th>TP / FP / FN / TN (min)</th>
                  <th>Min POD</th>
                  <th>Min FAR (ratio) / POFD</th>
                  <th>Min TSS [95% CI]</th>
                  <th>Min HSS</th>
                  <th>Event Hit Rate</th>
                </tr>
              </thead>
              <tbody>
                {[
                  ['3a Paired FITS — SoLEXS (NOT indep.)', nowcast.phase_3a_paired_days?.cmx_only?.per_minute?.tracks?.SoLEXS, nowcast.phase_3a_paired_days?.cmx_only?.per_event?.summary_by_track?.SoLEXS],
                  ['3a Paired FITS — HEL1OS (NOT indep.)', nowcast.phase_3a_paired_days?.cmx_only?.per_minute?.tracks?.HEL1OS, nowcast.phase_3a_paired_days?.cmx_only?.per_event?.summary_by_track?.HEL1OS],
                  ['3a Paired FITS — Either (NOT indep.)', nowcast.phase_3a_paired_days?.cmx_only?.per_minute?.tracks?.Either, nowcast.phase_3a_paired_days?.cmx_only?.per_event?.summary_by_track?.Either],
                  ['3b 25-Day Parquet — SoLEXS (INDEP.)', nowcast.phase_3b_parquet_25days_solexs_only?.cmx_only?.per_minute?.tracks?.SoLEXS, nowcast.phase_3b_parquet_25days_solexs_only?.cmx_only?.per_event?.summary_by_track?.SoLEXS],
                ].map(([label, minObj, evObj]) => {
                  const m = minObj?.metrics
                  const ci = minObj?.bootstrap_cis
                  return (
                    <tr key={label}>
                      <td><b>{label}</b></td>
                      <td>{m ? `${m.tp} / ${m.fp} / ${m.fn} / ${m.tn}` : '—'}</td>
                      <td>{fmt(m?.pod, 3)}</td>
                      <td>{fmt(m?.far_ratio, 3)} / {fmt(m?.pofd, 4)}</td>
                      <td>{fmt(m?.tss, 3)} {fmtCI(ci?.tss, 3)}</td>
                      <td>{fmt(m?.hss, 3)}</td>
                      <td>{evObj ? `${evObj.hits}/${evObj.covered_official_events} (${fmtPct(evObj.event_pod)})` : '—'}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
          <p className="muted" style={{ marginTop: 12 }}>
            <b>3b Per-Class Recall (C/M/X):</b> M-class{' '}
            {nowcast.phase_3b_parquet_25days_solexs_only?.cmx_only?.per_event?.summary_by_track?.SoLEXS?.by_class?.M?.hits ?? 0}/
            {nowcast.phase_3b_parquet_25days_solexs_only?.cmx_only?.per_event?.summary_by_track?.SoLEXS?.by_class?.M?.total ?? 0}{' '}
            · C-class{' '}
            {nowcast.phase_3b_parquet_25days_solexs_only?.cmx_only?.per_event?.summary_by_track?.SoLEXS?.by_class?.C?.hits ?? 0}/
            {nowcast.phase_3b_parquet_25days_solexs_only?.cmx_only?.per_event?.summary_by_track?.SoLEXS?.by_class?.C?.total ?? 0}{' '}
            · 0 X events observed. <b>3c Unmatched HEL1OS ({nowcast.phase_3c_unmatched_helios?.unmatched_to_official_2026_cmx?.length ?? 9} triggers on 2026-07-30):</b>{' '}
            unverified hypotheses only (sub-GOES HXR microflares, 1.0 counts/s floor sensitivity, or unmodeled particle/background drift).
          </p>
        </section>
      )}

      {/* Phase 4: PRELIMINARY Calibration */}
      {!calib ? (
        <NotAvailable title="Phase 4: PRELIMINARY Empirical SoLEXS-to-GOES Calibration" reason={arts.solexs_goes_calibration?.reason} />
      ) : (
        <section className="card">
          <div className="card-title">Phase 4: PRELIMINARY Experimental Class Estimate (SoLEXS Peak → GOES XRSB Flux)</div>
          <div className="science-note" style={{ borderColor: '#7a3340', background: '#2b161b', color: '#ffb8c2' }}>
            <AlertTriangle size={18} style={{ flexShrink: 0 }} />
            <span>
              <b>{calib.status}:</b> Observed range is {fmt(calib.observed_range?.solexs_peak_counts_min, 1)}–{fmt(calib.observed_range?.solexs_peak_counts_max, 1)} counts/s
              ({calib.matching_summary?.counts_by_class_all?.B_or_below ?? 0} B, {calAllC} C, {calib.matching_summary?.counts_by_class_all?.M ?? 0} M,{' '}
              <b>0 X events</b>). {calib.observed_range?.extrapolation_warning}
            </span>
          </div>
          <div className="metrics-grid cols-4">
            <div className="metric warn">
              <span>Majority Baseline (Always-C)</span>
              <strong>{fmtPct(majorityAllRate)}</strong>
              <small>All {calAllC}/{totalCalAll} · Holdout {holdoutC}/{holdoutTotal} ({fmtPct(majorityHoldoutRate)})</small>
            </div>
            <div className="metric">
              <span>OLS Holdout Accuracy (n={holdoutTotal})</span>
              <strong>{fmtPct(calib.chronological_split?.holdout_test_ols?.class_accuracy)}</strong>
              <small>MAE log10 {fmt(calib.chronological_split?.holdout_test_ols?.mae_log10_flux, 4)} · R² {fmt(calib.chronological_split?.holdout_test_ols?.r2_log10_flux, 3)}</small>
            </div>
            <div className="metric good">
              <span>Huber Holdout Accuracy</span>
              <strong>{fmtPct(calib.chronological_split?.holdout_test_huber?.class_accuracy)}</strong>
              <small>MAE log10 {fmt(calib.chronological_split?.holdout_test_huber?.mae_log10_flux, 4)} · R² {fmt(calib.chronological_split?.holdout_test_huber?.r2_log10_flux, 3)}</small>
            </div>
            <div className="metric">
              <span>LOOCV (OLS / Huber, n={calib.loocv_all_events?.ols?.n})</span>
              <strong>{fmtPct(calib.loocv_all_events?.ols?.class_accuracy)} / {fmtPct(calib.loocv_all_events?.huber?.class_accuracy)}</strong>
              <small>Typical factor {fmt(calib.loocv_all_events?.ols?.typical_flux_factor_10_pow_mae, 2)}x / {fmt(calib.loocv_all_events?.huber?.typical_flux_factor_10_pow_mae, 2)}x</small>
            </div>
          </div>

          <h4 style={{ marginTop: 12 }}>Per-Class Counts & Accuracy (PRELIMINARY)</h4>
          <div className="table-wrap" style={{ marginBottom: 14 }}>
            <table className="metrics-table">
              <thead>
                <tr>
                  <th>Evaluation / Estimator</th>
                  <th>Overall Acc (vs Always-C)</th>
                  <th>Per-Class Counts & Accuracy</th>
                </tr>
              </thead>
              <tbody>
                {[
                  ['Holdout OLS', calib.chronological_split?.holdout_test_ols, majorityHoldoutRate],
                  ['Holdout Huber', calib.chronological_split?.holdout_test_huber, majorityHoldoutRate],
                  ['LOOCV OLS', calib.loocv_all_events?.ols, majorityAllRate],
                  ['LOOCV Huber', calib.loocv_all_events?.huber, majorityAllRate],
                ].map(([label, evalObj, baseAcc]) => (
                  <tr key={label}>
                    <td><b>{label}</b> (n={evalObj?.n ?? '—'})</td>
                    <td>{fmtPct(evalObj?.class_accuracy)} (Always-C {fmtPct(baseAcc)})</td>
                    <td>
                      {perClassAccuracySummary(evalObj).map((c) => `${c.cls}: ${c.correct}/${c.total} (${fmtPct(c.acc)})`).join(' · ')}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <ResponsiveContainer width="100%" height={290}>
            <ScatterChart margin={{ top: 14, right: 24, bottom: 12, left: 10 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#233044" />
              <XAxis type="number" dataKey="log10_solexs" name="log10(SoLEXS peak)" domain={['auto', 'auto']} />
              <YAxis type="number" dataKey="log10_goes" name="log10(GOES peak W/m²)" domain={[-6.4, -3.8]} />
              <Tooltip
                {...darkTooltip}
                formatter={(v) => Number(v).toFixed(3)}
                labelFormatter={() => ''}
                content={({ active, payload: tipPayload }) => {
                  if (!active || !tipPayload?.length) return null
                  const pt = tipPayload[0].payload
                  return (
                    <div className="recharts-default-tooltip" style={{ padding: 10, fontSize: 12, color: '#eaf1ff' }}>
                      <div style={{ color: '#9ed0ff', fontWeight: 600 }}>{pt.flare_class} ({pt.split}, {pt.date_str})</div>
                      <div>SoLEXS peak: {pt.solexs_peak_counts} counts/s</div>
                      <div>GOES XRSB: {fmtSci(pt.xrsb_irrad)} W/m²</div>
                    </div>
                  )
                }}
              />
              <Legend />
              <ReferenceLine y={-6} stroke="#ffd06b" strokeDasharray="3 3" label={{ value: 'C (1e-6)', position: 'insideTopRight', fill: '#ffd06b', fontSize: 10 }} />
              <ReferenceLine y={-5} stroke="#ff8b6b" strokeDasharray="3 3" label={{ value: 'M (1e-5)', position: 'insideTopRight', fill: '#ff8b6b', fontSize: 10 }} />
              <ReferenceLine y={-4} stroke="#ff4d6d" strokeDasharray="3 3" label={{ value: 'X (1e-4, NOT OBSERVED)', position: 'insideTopRight', fill: '#ff8d9f', fontSize: 10 }} />
              <Scatter name="Chronological Fit Set (2025-09-01..23)" data={scatterSplit.fit} fill="#6da9ff" />
              <Scatter name="Holdout Test Set (2025-09-25..2026-08-01)" data={scatterSplit.test} fill="#ff8b6b" />
            </ScatterChart>
          </ResponsiveContainer>

          <ul className="muted" style={{ marginTop: 10 }}>
            {(calib.matching_summary?.small_sample_warnings || []).map((w, i) => <li key={i}>{w}</li>)}
          </ul>
        </section>
      )}
    </div>
  )
}

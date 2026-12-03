import { useCallback, useEffect, useMemo, useState } from 'react'
import { Activity, AlertTriangle, BarChart3, Database, FlaskConical, Menu, Radio, Radar, Satellite, ShieldCheck, X } from 'lucide-react'
import { Area, AreaChart, Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from './lib/api'
import ForecastPanel from './components/ForecastPanel'
import ResearchPanel from './components/ResearchPanel'
import './App.css'

const nav = [['Overview', Activity], ['Live Telemetry', Radio], ['Nowcasting', Radar], ['Flare Detection', Satellite], ['Forecast', Activity], ['Model Evaluation', BarChart3], ['Research', FlaskConical], ['Dataset', Database], ['About / Methodology', ShieldCheck]]
const nf = new Intl.NumberFormat('en-US')
const pct = (value) => `${(Number(value || 0) * 100).toFixed(2)}%`
const value = (number, digits = 3) => (number === null || number === undefined || Number.isNaN(Number(number))) ? '—' : Number(number).toFixed(digits)
const when = (time) => time ? String(time).replace('T', ' ').slice(0, 19) : 'Unavailable'
const fmtCI = (ci, digits = 4) => (!ci || ci.ci_low === null || ci.ci_low === undefined) ? '—' : `[${Number(ci.ci_low).toFixed(digits)}, ${Number(ci.ci_high).toFixed(digits)}]`
const wilsonCI = (hits, total) => {
  if (!total || total <= 0) return null
  const z = 1.959963984540054
  const z2 = z * z
  const p = hits / total
  const denom = 1 + z2 / total
  const center = (p + z2 / (2 * total)) / denom
  const half = (z * Math.sqrt((p * (1 - p)) / total + z2 / (4 * total * total))) / denom
  return [Math.max(0, center - half), Math.min(1, center + half)]
}
const fmtPctInterval = (ci) => ci ? `[${(ci[0] * 100).toFixed(1)}%, ${(ci[1] * 100).toFixed(1)}%]` : '—'
const toUtcMs = (ts) => {
  const s = String(ts || '')
  return Date.parse(/(Z|[+-]\d{2}:?\d{2})$/.test(s) ? s : `${s}Z`)
}
const darkTooltip = {
  contentStyle: { backgroundColor: '#0f1b2d', border: '1px solid #355174', borderRadius: 6, color: '#eaf1ff' },
  labelStyle: { color: '#9ed0ff', fontWeight: 600 },
  itemStyle: { color: '#eaf1ff' },
}
const Card = ({ title, children, className = '' }) => <section className={`card ${className}`}><div className="card-title">{title}</div>{children}</section>
const Metric = ({ label, value: display, hint, tone = '' }) => <div className={`metric ${tone}`}><span>{label}</span><strong>{display}</strong>{hint && <small>{hint}</small>}</div>
const Empty = ({ children }) => <div className="empty">{children}</div>

// Row 15629 in aditya_synced_timeline (2026-07-30 16:20:30 UTC): after advancing 955 rows
// to warm up the 900s causal background, +30 steps hits the real HEL1OS trigger at 16:36:54 UTC.
const FLARE_DEMO_START_INDEX = 15629
const FLARE_DEMO_WARMUP_STEPS = 955

export default function App() {
  const [page, setPage] = useState('Overview')
  const [drawer, setDrawer] = useState(false)
  const [range, setRange] = useState(900)
  const [sourceFilter, setSourceFilter] = useState('ALL')
  const [selectedEvent, setSelectedEvent] = useState(null)
  const [liveReplay, setLiveReplay] = useState(null)
  const [replaying, setReplaying] = useState(false)
  const [liveError, setLiveError] = useState('')
  const [reloadTick, setReloadTick] = useState(0)
  const [state, setState] = useState({ loading: true, error: '', data: {} })

  const retryConnection = useCallback(() => {
    setState((prev) => ({ ...prev, loading: true, error: '' }))
    setReloadTick((tick) => tick + 1)
  }, [])

  useEffect(() => {
    let active = true
    const get = (path) => api.get(path).then((response) => response.data)
    Promise.allSettled([
      get('/health'), get('/status'), get(`/telemetry?limit=${range}`), get('/telemetry/latest'), get('/model/status'), get('/model/prediction'),
      get('/evaluation'), get('/evaluation/confusion-matrix'), get('/evaluation/class-distribution'), get('/evaluation/temporal'), get('/evaluation/false-positives'), get('/dataset'), get('/features'),
      get('/nowcasting/summary'), get('/nowcasting/solexs?limit=100'), get('/nowcasting/helios?limit=100'), get('/nowcasting/master?limit=100'), get('/nowcast/live'),
      get('/forecast/status'), get('/forecast/backtest'), get('/experiments/summary'),
    ]).then((settled) => {
      if (!active) return
      const items = settled.map((item) => item.status === 'fulfilled' ? item.value : null)
      if (!items[0]) {
        setState({ loading: false, error: 'The KARN API is unavailable at http://127.0.0.1:8001/api. Start the FastAPI backend and click Retry.', data: {} })
        return
      }
      setState({
        loading: false,
        error: '',
        data: {
          health: items[0], status: items[1], telemetry: items[2], latest: items[3], model: items[4], prediction: items[5],
          evaluation: items[6], matrix: items[7], distributions: items[8], temporal: items[9], falsePositives: items[10],
          dataset: items[11], features: items[12], nowcasting: items[13], nowcastSolexs: items[14], nowcastHelios: items[15],
          nowcastMaster: items[16], forecastStatus: items[18], forecastBacktest: items[19], experiments: items[20],
        },
      })
      setLiveReplay(items[17])
    }).catch((error) => {
      if (active) setState({ loading: false, error: error.response?.data?.detail || 'The KARN API is unavailable at http://127.0.0.1:8001/api. Start the FastAPI backend and click Retry.', data: {} })
    })
    return () => { active = false }
  }, [range, reloadTick])

  const replay = useCallback(async (path) => {
    try { setLiveError(''); setLiveReplay((await api.post(path)).data) }
    catch (error) { setLiveError(error.response?.data?.detail || 'Replay control is unavailable.') }
  }, [])

  const jumpToFlareDemo = useCallback(async () => {
    setReplaying(false)
    setLiveError('')
    try {
      await api.post(`/nowcast/replay/reset?start_index=${FLARE_DEMO_START_INDEX}`)
      const warmed = await api.post(`/nowcast/replay/advance?steps=${FLARE_DEMO_WARMUP_STEPS}`)
      setLiveReplay(warmed.data)
      setReplaying(true)
    } catch (error) {
      setLiveError(error.response?.data?.detail || 'Unable to jump to the flare replay window.')
    }
  }, [])

  useEffect(() => {
    if (page !== 'Nowcasting' || !replaying) return undefined
    const timer = setInterval(() => replay('/nowcast/replay/advance?steps=60'), 700)
    return () => clearInterval(timer)
  }, [page, replay, replaying])

  useEffect(() => {
    if (page !== 'Nowcasting' || replaying) return undefined
    const refresh = async () => { try { setLiveReplay((await api.get('/nowcast/live')).data) } catch { /* status panel keeps last state */ } }
    refresh()
    const timer = setInterval(refresh, 3000)
    return () => clearInterval(timer)
  }, [page, replaying])

  const d = state.data
  const plot = useMemo(() => (d.telemetry?.data || []).map((item) => ({ ...item, time: item.timestamp?.slice(11, 19), solexs: +item.solexs_flux, helios: +item.hel1os_flux, rate: +item.solexs_rate, anomaly: +(item.anomaly_flag || 0) })), [d.telemetry])
  const fp = d.falsePositives
  const diag = d.evaluation?.legacy_exploratory_diagnostic
  const officialEvents = d.dataset?.official_usable_events || d.evaluation?.official_usable_events
  const classData = useMemo(() => Object.entries(d.distributions?.partition_label_rows || {}).map(([split, counts]) => ({
    split,
    Quiet: counts.quiet || 0,
    C: counts.C || 0,
    M: counts.M || 0,
  })), [d.distributions])
  const masterEvents = useMemo(() => d.nowcastMaster?.data || [], [d.nowcastMaster])
  const visibleEvents = useMemo(() => masterEvents.filter((event) => sourceFilter === 'ALL' || event.detection_source === sourceFilter), [masterEvents, sourceFilter])
  const latestNowcast = masterEvents[0]
  const liveChart = useMemo(() => (liveReplay?.recent_telemetry || []).map((item) => ({ ...item, time: String(item.timestamp).slice(11, 19) })), [liveReplay])
  const latestSoLEXS = liveReplay?.latest_solexs_reading ?? liveReplay?.solexs?.observation?.raw_value
  const latestHEL1OS = liveReplay?.latest_hel1os_reading ?? liveReplay?.helios?.observation?.raw_value
  const sourceStatus = liveReplay?.source_status || (liveReplay?.replay?.complete ? 'REPLAY_COMPLETE' : liveReplay?.replay ? 'REAL_ARCHIVE_AVAILABLE' : null)
  const connectionStatus = liveReplay?.connection_status || (liveReplay?.replay ? 'LOCAL_REAL_TELEMETRY_AVAILABLE' : null)
  const parquetRidge = d.forecastBacktest?.solexs_parquet?.all_dates?.overall?.ridge
  const parquetPers = d.forecastBacktest?.solexs_parquet?.all_dates?.overall?.persistence

  const nowcastEval = d.experiments?.artifacts?.nowcast_event_eval?.data
  const nc3b = nowcastEval?.phase_3b_parquet_25days_solexs_only
  const nc3a = nowcastEval?.phase_3a_paired_days
  const min3b = nc3b?.cmx_only?.per_minute?.tracks?.SoLEXS?.metrics
  const min3bCI = nc3b?.cmx_only?.per_minute?.tracks?.SoLEXS?.bootstrap_cis
  const ev3b = nc3b?.cmx_only?.per_event?.summary_by_track?.SoLEXS
  const mClass = ev3b?.by_class?.M
  const cClass = ev3b?.by_class?.C
  const xClass = ev3b?.by_class?.X
  const ev3bMatch = nc3b?.cmx_only?.per_event?.detection_matching_counts?.SoLEXS
  const allEvWilson = ev3b ? wilsonCI(ev3b.hits, ev3b.covered_official_events) : null
  const mWilson = mClass ? wilsonCI(mClass.hits, mClass.total) : null
  const cWilson = cClass ? wilsonCI(cClass.hits, cClass.total) : null
  const helios3aMin = nc3a?.cmx_only?.per_minute?.tracks?.HEL1OS?.metrics
  const helios3aEv = nc3a?.cmx_only?.per_event?.summary_by_track?.HEL1OS
  const helios3aMatch = nc3a?.cmx_only?.per_event?.detection_matching_counts?.HEL1OS
  const solexs3aMin = nc3a?.cmx_only?.per_minute?.tracks?.SoLEXS?.metrics
  const solexs3aEv = nc3a?.cmx_only?.per_event?.summary_by_track?.SoLEXS
  const either3aMin = nc3a?.cmx_only?.per_minute?.tracks?.Either?.metrics
  const either3aEv = nc3a?.cmx_only?.per_event?.summary_by_track?.Either

  const causalLatest = d.prediction?.causal_detector_at_latest
  const latestSolexsCounts = causalLatest?.solexs_flux ?? d.latest?.observation?.solexs_flux
  const latestLabelToken = causalLatest?.historical_source_label ?? d.prediction?.historical_source_label ?? d.latest?.observation?.original_class
  const latestIsQuiet = latestLabelToken === 0 && (!causalLatest?.master_state || causalLatest.master_state === 'NORMAL')

  const limitation = <div className="science-note"><ShieldCheck size={18} /><span><b>Scientific status:</b> Deterministic causal nowcasting (<code>ml/nowcasting.py</code>) is primary. Only {d.dataset?.paired_days ?? 2} paired days ({officialEvents?.C ?? 3} C, {officialEvents?.M ?? 1} M, {officialEvents?.X ?? 0} X official NOAA <b>events</b>) exist on disk, which is insufficient for supervised deep-learning generalization; the neural classifier is an exploratory baseline only.</span></div>

  let body
  if (state.loading) body = <Empty>Loading real processed telemetry, official provenance artifacts, and causal nowcasting catalogues…</Empty>
  else if (state.error) body = (
    <Empty>
      <AlertTriangle size={28} />
      <div>{state.error}</div>
      <button type="button" className="action-btn primary" onClick={retryConnection}>Retry Connection</button>
    </Empty>
  )
  else if (page === 'Overview') body = <>
    {limitation}
    <div className="metrics-grid">
      <Metric label="Primary nowcasting" value="Causal (T=0)" hint="deterministic SoLEXS/HEL1OS state machine" tone="good" />
      <Metric label="Forecasting" value="Ridge (T+120s)" hint={d.forecastStatus?.model_available ? '600s COUNTS model ready' : 'model missing'} tone={d.forecastStatus?.model_available ? 'good' : 'warn'} />
      <Metric label="Paired days" value={`${d.dataset?.paired_days ?? 2} days`} hint={`${nf.format(d.dataset?.paired_rows || 0)} synchronized rows`} />
      <Metric label="Official NOAA events" value={`${officialEvents?.C ?? 3} C · ${officialEvents?.M ?? 1} M · ${officialEvents?.X ?? 0} X`} hint="overlapping paired FITS coverage" />
      <Metric label="Master causal events" value={d.nowcasting?.counts?.master ?? '—'} hint={`${d.nowcasting?.counts?.solexs ?? 0} SoLEXS · ${d.nowcasting?.counts?.helios ?? 0} HEL1OS`} />
      <Metric
        label="Indep. 25d minute-level precision"
        value={min3b ? pct(min3b.precision) : '—'}
        hint={ev3b ? `flagged minutes inside NOAA flare windows · ${ev3b.hits}/${ev3b.covered_official_events} events` : 'independent SoLEXS benchmark'}
        tone="good"
      />
    </div>
    <Card title={`Independent nowcaster validation (SoLEXS · ${min3bCI?.tss?.n_days ?? 25} days of 2025 · ${ev3b?.covered_official_events ?? 139} official NOAA events)`}>
      {ev3b && min3b ? (
        <>
          <div className="metrics-grid cols-4">
            <Metric
              label="Events detected"
              value={`${ev3b.hits}/${ev3b.covered_official_events} (${pct(ev3b.event_pod)})`}
              hint={`95% Wilson CI ${fmtPctInterval(allEvWilson)}${ev3bMatch ? ` · ${ev3bMatch.unmatched} of ${ev3bMatch.detected} detected events had no NOAA match` : ''}`}
              tone="good"
            />
            <Metric
              label="Minute-level precision (flagged minutes inside NOAA flare windows)"
              value={pct(min3b.precision)}
              hint={`${nf.format(min3b.tp)} TP · ${nf.format(min3b.fp)} FP (FAR ${value(min3b.far_ratio, 4)})`}
              tone="good"
            />
            <Metric
              label="M-class & C-class recall"
              value={`M ${mClass?.hits}/${mClass?.total} · C ${cClass?.hits}/${cClass?.total}`}
              hint={`M CI ${fmtPctInterval(mWilson)} · C CI ${fmtPctInterval(cWilson)}`}
            />
            <Metric
              label="Per-minute TSS [95% CI]"
              value={value(min3b.tss, 4)}
              hint={`${fmtCI(min3bCI?.tss, 4)} · HSS ${value(min3b.hss, 4)}`}
            />
          </div>
          <p className="muted">
            {ev3bMatch ? <><b>Event-level false alarms:</b> {ev3bMatch.unmatched} of {ev3bMatch.detected} detected events had no NOAA match. </> : null}
            Minute-level recall is low (the detector flags the conspicuous part of each flare); {xClass?.total ?? 0} X-class events in the data.
          </p>
        </>
      ) : (
        <p className="muted">Independent 25-day validation JSON not available.</p>
      )}
      <p className="muted" style={{ marginBottom: 0 }}>Exploratory CNN-LSTM: archived baseline, not used for decisions.</p>
    </Card>
    <div className="split-grid equal">
      <Card title="Engine 1: Nowcasting (T = 0s · SoLEXS + HEL1OS)">
        <p className="lead">Deterministic causal detector with 15s median smoothing, 900s trailing 20th-percentile background, and 30s persistence trigger.</p>
        <div className="facts">
          <span>Master events <b>{d.nowcasting?.counts?.master ?? '—'}</b></span>
          <span>Latest causal event <b>{when(latestNowcast?.peak_time)}</b></span>
          <span>25d SoLEXS M-class recall <b>{mClass ? `${mClass.hits}/${mClass.total} (${pct(mClass.event_pod)})` : '—'}</b></span>
        </div>
        <button type="button" className="action-btn primary" onClick={() => setPage('Nowcasting')}>Open Causal Nowcasting Replay</button>
      </Card>
      <Card title="Engine 2: Forecasting (T + 120s · Ridge over 600s COUNTS)">
        <p className="lead">Ridge regression consumes 600 strictly chronological 1s observations of <code>solexs_flux</code> (COUNTS, counts/s) to forecast +120s ahead.</p>
        <div className="facts">
          <span>Model status <b>{d.forecastStatus?.model_available ? 'Available' : 'Unavailable'}</b></span>
          <span>Local backtest R² <b>{parquetRidge?.r2 !== undefined ? value(parquetRidge.r2, 4) : '—'}</b></span>
          <span>Local backtest MAE <b>{parquetRidge?.mae !== undefined ? `${value(parquetRidge.mae, 2)} counts/s` : '—'}</b></span>
        </div>
        <button type="button" className="action-btn primary" onClick={() => setPage('Forecast')}>Open 120s Forecast Panel</button>
      </Card>
    </div>
    <div className="split-grid">
      <Card title="Processed telemetry overview"><TelemetryChart data={plot} /></Card>
      <Card title="Data & Evaluation Provenance">
        <div className="facts">
          <span>Paired SoLEXS+HEL1OS <b>{d.dataset?.paired_days ?? 2} days ({nf.format(d.dataset?.paired_rows || 0)} rows)</b></span>
          <span>SoLEXS-only Parquet <b>{d.dataset?.solexs_only_parquet_days ?? 25} days ({nf.format(d.dataset?.solexs_only_parquet_rows || 0)} rows)</b></span>
          <span>Latest observation <b>{when(d.latest?.observation?.timestamp)}</b></span>
          <span>Exploratory FPs <b>{nf.format(diag?.false_positive_windows || 0)} windows</b></span>
        </div>
        <p className="muted">Causal rolling features use <code>closed=&apos;left&apos;</code>, 29-row split purge, zero raw-window overlap, and replay backgrounds exclude current/future samples.</p>
      </Card>
    </div>
  </>
  else if (page === 'Live Telemetry') body = <><div className="toolbar"><div><h2>Real processed telemetry</h2><p>Historical observations only — no external/live-feed interpolation.</p></div><label>Display samples <select value={range} onChange={(event) => setRange(+event.target.value)}><option value="300">300</option><option value="900">900</option><option value="3000">3,000</option></select></label></div><div className="chart-stack"><Card title="SoLEXS and HEL1OS flux"><TelemetryChart data={plot} /></Card><Card title="SoLEXS rate and anomaly flag"><ResponsiveContainer width="100%" height={280}><LineChart data={plot} margin={{ top: 10, right: 20, left: 6, bottom: 5 }}><CartesianGrid strokeDasharray="3 3" stroke="#233044" /><XAxis dataKey="time" minTickGap={50} /><YAxis /><Tooltip {...darkTooltip} /><Legend /><Line dataKey="rate" name="SoLEXS rate" stroke="#c4a7ff" dot={false} /><Line dataKey="anomaly" name="Anomaly flag" stroke="#ff8b6b" dot={false} /></LineChart></ResponsiveContainer></Card></div></>
  else if (page === 'Nowcasting') body = <>
    <div className="nowcast-banner"><div><span className="eyebrow">KARN PRIMARY NOWCAST · CAUSAL HISTORICAL REPLAY</span><h2>Sequential causal detection on real saved telemetry</h2><p>This is not a live Aditya-L1 feed. The replay feeds real observations in timestamp order; each decision only uses current and earlier observations.</p></div><div className={`nowcast-alert ${liveReplay?.master?.state !== 'NORMAL' ? 'triggered' : ''}`}><b>{liveReplay?.master?.state || 'Waiting for telemetry'}</b><span>{liveReplay?.master?.source ? `Source: ${liveReplay.master.source}` : liveReplay?.message || 'Historical replay is ready.'}</span></div></div>
    <Card title="NOWCASTING MODE">
      <div className="replay-controls">
        <div>
          <b>Mode: {liveReplay?.source_mode || 'REAL_ADITYA_L1_HISTORICAL_REPLAY'}</b>
          <p className="muted">{liveReplay?.latest_timestamp ? `Current replay timestamp: ${when(liveReplay.latest_timestamp)}` : 'Replay begins with a causal background warm-up.'} · {liveReplay?.replay?.cursor ?? 0}/{liveReplay?.replay?.total_observations ?? '—'} observations consumed.</p>
          <div className="facts">
            <span>Connection/data source <b>REAL ADITYA-L1 HISTORICAL REPLAY</b></span>
            <span>Latest SoLEXS <b>{latestSoLEXS ?? '—'}</b></span>
            <span>Latest HEL1OS <b>{latestHEL1OS ?? '—'}</b></span>
            <span>Source status <b>{sourceStatus || '—'}</b></span>
            <span>Connection <b>{connectionStatus || '—'}</b></span>
          </div>
        </div>
        <div className="control-buttons">
          <button onClick={() => { setReplaying(false); replay('/nowcast/replay/reset?start_index=0') }}>RESET</button>
          <button className="action-btn primary" onClick={jumpToFlareDemo}>JUMP TO REAL FLARE EVENT</button>
          <button onClick={() => { setReplaying(true); replay('/nowcast/replay/advance?steps=1') }}>START</button>
          <button onClick={() => setReplaying(false)}>PAUSE</button>
          <button onClick={() => replay('/nowcast/replay/advance?steps=60')}>ADVANCE 60 SECONDS</button>
          <button className={replaying ? 'active-control' : ''} onClick={() => setReplaying(!replaying)}>{replaying ? 'PAUSE AUTO REPLAY' : 'AUTO REPLAY'}</button>
        </div>
      </div>
      <p className="muted">Tip: <b>JUMP TO REAL FLARE EVENT</b> resets to <code>2026-07-30 16:20:30</code>, warms up 955 causal baseline samples, and plays the real <code>16:36:54</code> HEL1OS trigger through recovery in ~10 seconds.</p>
      {liveError && <p className="inline-error">{liveError}</p>}
    </Card>
    <div className="metrics-grid nowcast-metrics"><Metric label="SoLEXS state" value={liveReplay?.solexs?.state || '—'} hint={liveReplay?.solexs?.active_event ? `triggered ${when(liveReplay.solexs.active_event.trigger_time)}` : 'independent causal detector'} /><Metric label="HEL1OS state" value={liveReplay?.helios?.state || '—'} hint={liveReplay?.helios?.active_event ? `triggered ${when(liveReplay.helios.active_event.trigger_time)}` : 'independent causal detector'} /><Metric label="Master state" value={liveReplay?.master?.state || '—'} hint={liveReplay?.master?.source || 'no active source'} /><Metric label="Replay data" value={liveReplay?.replay?.complete ? 'Complete' : 'Streaming'} hint="real historical observations" /></div>
    <div className="split-grid"><Card title="LIVE X-RAY REPLAY"><LiveReplayChart data={liveChart} /><p className="muted">Lines show current replay telemetry, causal background, and the current detector threshold. No future peak or end is supplied while an event is developing.</p></Card><Card title="LIVE NOWCAST ALERT"><LiveAlert replay={liveReplay} /></Card></div>
    <div className="section-divider"><span>HISTORICAL / OFFLINE ANALYSIS</span></div>
    <div className="metrics-grid nowcast-metrics"><Metric label="SoLEXS events" value={d.nowcasting?.counts?.solexs ?? '—'} hint="all 3 on 2026-08-01" /><Metric label="HEL1OS events" value={d.nowcasting?.counts?.helios ?? '—'} hint="all 13 on 2026-07-30" /><Metric label="Master events" value={d.nowcasting?.counts?.master ?? '—'} hint="temporally associated catalogue" /><Metric label="Both-source events" value={d.nowcasting?.counts?.both ?? '—'} hint="0 co-triggers within 300s" /></div>
    <p className="muted" style={{ marginBottom: 16 }}><b>Why Both-source = 0:</b> All 13 HEL1OS triggers occurred on <code>2026-07-30</code>, while all 3 SoLEXS triggers occurred on <code>2026-08-01</code> (where HEL1OS 15s-median flux stayed <code>0.0</code>). Neither channel was forced to synthesize a <code>BOTH</code> event.</p>
    <div className="split-grid">
      <Card title="SOLEXS NOWCAST">
        <NowcastSignalChart data={plot} events={d.nowcastSolexs?.data || []} signal="solexs" label="SoLEXS flux" color="#6da9ff" />
        <p className="muted">SoLEXS did not trigger on the slow 2026-07-30 rise (max ratio 2.98 &lt; {value(d.nowcasting?.parameters?.solexs?.ratio_threshold ?? 3.0, 1)} threshold).</p>
        <p className="muted">{d.nowcasting?.counts?.solexs} detected events using causal smoothing, a trailing low-quantile background, duration, and recovery rules.</p>
      </Card>
      <Card title="HEL1OS NOWCAST">
        <NowcastSignalChart data={plot} events={d.nowcastHelios?.data || []} signal="helios" label="HEL1OS flux" color="#ffd06b" />
        <p className="muted">{d.nowcasting?.counts?.helios} independently detected events (dashed peak markers). Anomaly flags are reported in each catalogue event.</p>
      </Card>
    </div>
    <Card title="MASTER FLARE CATALOGUE"><div className="catalogue-toolbar"><p className="muted">Filter and select a generated event for detailed algorithmic measurements.</p><label>Source <select value={sourceFilter} onChange={(event) => setSourceFilter(event.target.value)}><option value="ALL">All</option><option value="SoLEXS">SoLEXS only</option><option value="HEL1OS">HEL1OS only</option><option value="BOTH">Both</option></select></label></div><div className="catalogue-table"><table><thead><tr><th>Event</th><th>Start</th><th>Peak</th><th>End</th><th>Duration</th><th>Source</th><th>Intensity category</th><th>Score</th></tr></thead><tbody>{visibleEvents.map((event) => <tr key={event.master_event_id} onClick={() => setSelectedEvent(event)}><td>{event.master_event_id}</td><td>{when(event.start_time)}</td><td>{when(event.peak_time)}</td><td>{when(event.end_time)}</td><td>{event.duration_seconds}s</td><td><span className={`source-tag ${event.detection_source.toLowerCase()}`}>{event.detection_source}</span></td><td>{event.intensity_category}</td><td>{pct(event.detection_score)}</td></tr>)}</tbody></table>{!visibleEvents.length && <Empty>No catalogue events match this filter.</Empty>}</div></Card>
    {selectedEvent && <Card title="Selected master event"><div className="details-grid"><span>Event ID <b>{selectedEvent.master_event_id}</b></span><span>Detection source <b>{selectedEvent.detection_source}</b></span><span>Algorithmic category <b>{selectedEvent.intensity_category}</b></span><span>Detection score <b>{pct(selectedEvent.detection_score)}</b></span><span>SoLEXS peak / baseline <b>{selectedEvent.solexs_peak ?? 'Not available'} / {selectedEvent.solexs_baseline ?? 'Not available'}</b></span><span>HEL1OS peak / baseline <b>{selectedEvent.helios_peak ?? 'Not available'} / {selectedEvent.helios_baseline ?? 'Not available'}</b></span><span>Reference label <b>{selectedEvent.historical_reference_label || 'Not available'}</b></span><span>Match separation <b>{selectedEvent.matching_time_difference_seconds ?? 'Not available'}{selectedEvent.matching_time_difference_seconds === null ? '' : ' s'}</b></span></div><p className="muted">Reference label is historical context only. The detector has not independently assigned an absolute C/M/X class.</p></Card>}
  </>
  else if (page === 'Flare Detection') body = <>
    <div className={d.prediction?.predicted_class === 'Flare' && latestIsQuiet ? 'prediction-grid' : ''}>
      <div className="prediction-card">
        <div>
          <span className="eyebrow">EXPLORATORY FROZEN-MODEL INFERENCE (SECONDARY)</span>
          <h2 className={d.prediction?.predicted_class === 'Flare' ? 'flare' : 'quiet'}>{d.prediction?.predicted_class || 'Unavailable'}</h2>
          <p>{when(d.prediction?.timestamp)} · latest available historical window</p>
        </div>
        <div className="probability">
          <span>P(Flare)</span>
          <strong>{pct(d.prediction?.probabilities?.flare)}</strong>
          <div className="meter"><i style={{ width: pct(d.prediction?.probabilities?.flare) }} /></div>
        </div>
      </div>
      {d.prediction?.predicted_class === 'Flare' && latestIsQuiet && (
        <div className="science-note warn-banner">
          <AlertTriangle size={22} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <b>Exploratory classifier flags Flare on a quiet window.</b> Consistent with the archived false-positive diagnostic (precision <b>{pct(diag?.flare_precision)}</b>, mean P(Flare) of false positives <b>{value(fp?.probability_summary?.false_positive_mean_flare_probability, 3)}</b>). Use the causal detector for decisions.
            <div className="facts" style={{ marginBottom: 0 }}>
              <span>Causal detector state <b>{causalLatest?.master_state || 'NORMAL'} (SoLEXS {causalLatest?.solexs_state || 'NORMAL'})</b></span>
              <span>Latest SoLEXS counts <b>{value(latestSolexsCounts, 1)} counts/s</b></span>
              <span>Verified label (23:59:46) <b>Quiet (class {latestLabelToken})</b></span>
            </div>
          </div>
        </div>
      )}
    </div>
    <div className="split-grid">
      <Card title="Inference provenance">
        <p>{d.prediction?.source}</p>
        <div className="facts">
          <span>Window <b>30 × 21</b></span>
          <span>Partition <b>{d.prediction?.window_partition}</b></span>
          <span>Output <b>Quiet vs Flare (exploratory)</b></span>
        </div>
        <p className="muted">{d.prediction?.note}</p>
      </Card>
      <Card title="Why causal nowcasting is primary">
        <p className="lead">{d.temporal?.verdict}</p>
        <p>Archived exploratory precision: <b>{pct(diag?.flare_precision)}</b> ({nf.format(diag?.false_positive_windows || 0)} false positives); validation flare windows: <b>{diag?.validation_flare_windows ?? 0}</b>.</p>
        <p className="muted">Use the Nowcasting view for primary causal flare detection.</p>
      </Card>
    </div>
  </>
  else if (page === 'Forecast') body = <ForecastPanel />
  else if (page === 'Research') body = <ResearchPanel />
  else if (page === 'Model Evaluation') body = <>
    {limitation}
    <div className="metrics-grid">
      <Metric label="Official usable flares" value={`${officialEvents?.C ?? 3} C · ${officialEvents?.M ?? 1} M · ${officialEvents?.X ?? 0} X`} hint="NOAA/NCEI 2026 overlaps" />
      <Metric label="Legacy test precision" value={pct(diag?.flare_precision)} hint="archived pre-official run" tone="bad" />
      <Metric label="Legacy false positives" value={nf.format(diag?.false_positive_windows || 0)} hint="quiet test windows" tone="bad" />
      <Metric label="Val flare examples" value={diag?.validation_flare_windows ?? 0} hint="threshold calibration blocked" tone="warn" />
      <Metric label="Local Ridge R²" value={parquetRidge?.r2 !== undefined ? value(parquetRidge.r2, 4) : '—'} hint="25-day SoLEXS sanity backtest" tone="good" />
      <Metric label="Local Ridge MAE" value={parquetRidge?.mae !== undefined ? value(parquetRidge.mae, 2) : '—'} hint={parquetPers?.mae !== undefined ? `counts/s vs ${value(parquetPers.mae, 2)} persistence` : 'counts/s'} />
    </div>
    <div className="split-grid">
      <Card title="Archived exploratory Quiet-window diagnostic">
        <div className="matrix">
          <Matrix label="True Quiet / Pred Quiet" value={d.matrix?.true_negative} />
          <Matrix label="True Quiet / Pred Flare (FP)" value={d.matrix?.false_positive} tone="bad" />
        </div>
        <p className="muted">{d.matrix?.note}</p>
      </Card>
      <Card title="Official per-second label counts (seconds (rows) in aditya_labels.csv)">
        <ResponsiveContainer width="100%" height={260}>
          <BarChart data={classData} margin={{ top: 10, right: 20, left: 6, bottom: 5 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#233044" />
            <XAxis dataKey="split" />
            <YAxis />
            <Tooltip {...darkTooltip} cursor={false} />
            <Legend />
            <Bar dataKey="Quiet" name="Quiet" fill="#6da9ff" />
            <Bar dataKey="C" name="C-class" fill="#ffd06b" />
            <Bar dataKey="M" name="M-class" fill="#ff8b6b" />
          </BarChart>
        </ResponsiveContainer>
      </Card>
    </div>
    <Card title={`Independent nowcaster validation (SoLEXS, ${min3bCI?.tss?.n_days ?? 25} days of 2025, ${ev3b?.covered_official_events ?? 139} NOAA events)`}>
      {min3b && ev3b ? (
        <>
          <div className="matrix" style={{ marginBottom: 14 }}>
            <Matrix label="True Flare / Det Flare (TP min)" value={min3b.tp} tone="good" />
            <Matrix label="False Positive (FP min)" value={min3b.fp} tone="bad" />
            <Matrix label="Missed Flare Minute (FN min)" value={min3b.fn} />
            <Matrix label="True Quiet / Normal (TN min)" value={min3b.tn} />
          </div>
          <div className="table-wrap">
            <table className="metrics-table">
              <thead>
                <tr>
                  <th>Benchmark / Track</th>
                  <th>POD [95% CI]</th>
                  <th>FAR [95% CI]</th>
                  <th>TSS [95% CI]</th>
                  <th>HSS [95% CI]</th>
                  <th>Minute-level precision (flagged minutes inside NOAA flare windows)</th>
                  <th>Event Recall (Wilson 95% CI)</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td><b>25d Parquet SoLEXS (INDEPENDENT)</b></td>
                  <td>{value(min3b.pod, 4)} {fmtCI(min3bCI?.pod, 4)}</td>
                  <td>{value(min3b.far_ratio, 4)} {fmtCI(min3bCI?.far_ratio, 4)}</td>
                  <td>{value(min3b.tss, 4)} {fmtCI(min3bCI?.tss, 4)}</td>
                  <td>{value(min3b.hss, 4)} {fmtCI(min3bCI?.hss, 4)}</td>
                  <td><b>{pct(min3b.precision)}</b></td>
                  <td>
                    {ev3b.hits}/{ev3b.covered_official_events} ({pct(ev3b.event_pod)}, CI {fmtPctInterval(allEvWilson)})
                  </td>
                </tr>
                <tr>
                  <td>25d SoLEXS by NOAA Class</td>
                  <td colSpan={6}>
                    <b>M-class:</b> {mClass?.hits}/{mClass?.total} ({pct(mClass?.event_pod)}, Wilson 95% CI {fmtPctInterval(mWilson)}) ·{' '}
                    <b>C-class:</b> {cClass?.hits}/{cClass?.total} ({pct(cClass?.event_pod)}, Wilson 95% CI {fmtPctInterval(cWilson)}) ·{' '}
                    <b>X-class:</b> {xClass?.total ?? 0} observed ·{' '}
                    {ev3bMatch ? <><b>{ev3bMatch.unmatched} of {ev3bMatch.detected} detected events had no NOAA match</b> ·{' '}</> : null}
                    <b>Median peak lag:</b> {ev3b.median_peak_lead_lag_sec > 0 ? `+${ev3b.median_peak_lead_lag_sec}` : ev3b.median_peak_lead_lag_sec}s (trigger lag {ev3b.median_causal_trigger_lead_lag_sec}s)
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
          <div className="science-note warn-banner" style={{ marginTop: 14, marginBottom: 0 }}>
            <AlertTriangle size={18} style={{ flexShrink: 0 }} />
            <span>
              <b>Important scope note:</b> The 2 paired 2026 days (<code>2026-07-30</code>, <code>2026-08-01</code>) are <b>in-sample for the detector parameters (NOT independent)</b> because <code>ml/nowcasting.py</code> thresholds were defined on those development days. <b>HEL1OS was evaluated only on those 2 paired days</b> (per-minute FAR <b>{value(helios3aMin?.far_ratio, 3)}</b>, {helios3aEv?.hits}/{helios3aEv?.covered_official_events} official event hits, {helios3aMatch?.unmatched ?? 9} unmatched triggers treated as hypotheses only; SoLEXS paired {solexs3aEv?.hits}/{solexs3aEv?.covered_official_events} hits, FAR {value(solexs3aMin?.far_ratio, 3)}; Either {either3aEv?.hits}/{either3aEv?.covered_official_events}, FAR {value(either3aMin?.far_ratio, 3)}).
            </span>
          </div>
        </>
      ) : (
        <p className="muted">Independent 25-day evaluation artifact missing.</p>
      )}
    </Card>
    <Card title="Primary nowcasting catalogue summary">
      <p className="lead">{d.nowcasting?.counts?.master} artifact-backed paired-day master events ({d.nowcasting?.counts?.solexs} SoLEXS, {d.nowcasting?.counts?.helios} HEL1OS, {d.nowcasting?.counts?.both} BOTH).</p>
    </Card>
    <Card title="False-positive analysis (archived exploratory classifier)">
      <div className="facts">
        <span>False-positive windows <b>{nf.format(fp?.false_positive_windows || 0)}</b></span>
        <span>Episodes <b>{fp?.episode_count || 0}</b></span>
        <span>Episodes ≥1 minute <b>{fp?.episodes_at_least_one_minute || 0}</b></span>
        <span>Largest episode <b>{fp?.largest_episode?.windows || '—'} windows</b></span>
      </div>
      <p className="muted">Largest episode: {when(fp?.largest_episode?.start)} to {when(fp?.largest_episode?.end)}. Mean P(Flare): false positives {value(fp?.probability_summary?.false_positive_mean_flare_probability, 6)}, true-negative Quiet {value(fp?.probability_summary?.true_negative_quiet_mean_flare_probability, 6)}.</p>
    </Card>
  </>
  else if (page === 'Dataset') body = <>
    <Card title="Dataset & Provenance Inventory">
      <div className="metrics-grid">
        <Metric label="Paired FITS days" value={d.dataset?.paired_days ?? 2} hint={`${nf.format(d.dataset?.paired_rows || 0)} synchronized rows`} />
        <Metric label="SoLEXS-only Parquet" value={`${d.dataset?.solexs_only_parquet_days ?? 25} days`} hint={`${nf.format(d.dataset?.solexs_only_parquet_rows || 0)} rows`} />
        <Metric label="Official NOAA flares" value={`${officialEvents?.C ?? 3} C · ${officialEvents?.M ?? 1} M · ${officialEvents?.X ?? 0} X`} hint="paired FITS overlaps" />
        <Metric label="Leakage safeguards" value="Causal" hint="closed='left' · 29-row purge · 0 overlap" tone="good" />
      </div>
    </Card>
    <div className="split-grid">
      <Card title="Pipeline">
        <ol className="pipeline">
          <li>Raw FITS telemetry (2 paired days)</li>
          <li>Parsing and MJDREF timestamp correction</li>
          <li>SoLEXS / HEL1OS 1s synchronization</li>
          <li>21 causal features (closed=&apos;left&apos;)</li>
          <li>Primary causal detector + replay (Phase A/B)</li>
          <li>Ridge 120s forecast on 600s COUNTS (solexs_flux)</li>
        </ol>
      </Card>
      <Card title="Nowcasting artifacts">
        <p className="muted">Generated deterministic detector catalogues are independent of supervised training labels.</p>
        <div className="facts">
          <span>SoLEXS catalogue <b>{d.nowcasting?.counts?.solexs ?? '—'} events</b></span>
          <span>HEL1OS catalogue <b>{d.nowcasting?.counts?.helios ?? '—'} events</b></span>
          <span>Master catalogue <b>{d.nowcasting?.counts?.master ?? '—'} events</b></span>
        </div>
        <p className="muted">Coverage: {when(d.nowcasting?.coverage?.start)} to {when(d.nowcasting?.coverage?.end)}.</p>
      </Card>
    </div>
  </>
  else body = <>
    <Card title="KARN methodology">
      <p className="lead">KARN separates deterministic causal nowcasting (T=0s) from Ridge count-rate forecasting (T+120s), backed exclusively by local saved telemetry and documented artifacts.</p>
      <div className="split-grid inner">
        <div>
          <h3>Primary nowcasting & causal controls</h3>
          <ul>
            <li>Independent SoLEXS and HEL1OS 15s causal median smoothing and 900s trailing background estimation.</li>
            <li>Background excludes current and future samples; state resets at partition boundaries.</li>
            <li>Sustained 30s persistence trigger, 30s recovery rule, and 300s cross-instrument association.</li>
            <li>21 causal features use <code>closed=&apos;left&apos;</code> with a 29-row split purge and zero raw-window overlap.</li>
          </ul>
        </div>
        <div>
          <h3>Forecasting & data provenance</h3>
          <ul>
            <li>Ridge regression consumes 600s raw SoLEXS <code>COUNTS</code> (<code>solexs_flux</code> in counts/s) and predicts 120s ahead.</li>
            <li>Two paired days ({officialEvents?.C ?? 3} C, {officialEvents?.M ?? 1} M, {officialEvents?.X ?? 0} X) are insufficient for supervised DL generalization; the frozen classifier remains exploratory only.</li>
            <li>Data: Aditya-L1 SoLEXS and HEL1OS; labels: NOAA/NCEI GOES flare reports (2025, 2026). Legacy prototypes are archived and not used. Fermi is not used (future work).</li>
          </ul>
        </div>
      </div>
      <p className="muted">KARN is research software, not an operational space-weather warning system. See <code>docs/MODEL_PROVENANCE.md</code> for full artifact history.</p>
    </Card>
    {limitation}
  </>

  return <div className="app-shell"><aside className={drawer ? 'sidebar open' : 'sidebar'}><div className="brand"><div className="brand-mark">K</div><div><b>KARN</b><small>Space Weather Intelligence</small></div><button className="close" onClick={() => setDrawer(false)}><X size={18} /></button></div><nav>{nav.map(([name, Icon]) => <button className={page === name ? 'active' : ''} key={name} onClick={() => { setPage(name); setDrawer(false) }}><Icon size={18} />{name}</button>)}</nav><div className="side-foot"><span className={`dot ${state.error ? 'offline' : ''}`} /> API {state.error ? 'unavailable' : state.loading ? 'connecting' : 'connected'}<small>Real-artifact mode</small></div></aside><main><header><button className="menu" onClick={() => setDrawer(true)}><Menu /></button><div><p className="eyebrow">RESEARCH PROTOTYPE</p><h1>{page}</h1></div><div className="status-pill"><AlertTriangle size={16} /> CAUSAL NOWCASTING · EXPLORATORY ML</div></header>{body}</main></div>
}

function TelemetryChart({ data }) {
  return data.length ? (
    <ResponsiveContainer width="100%" height={300}>
      <AreaChart data={data} margin={{ top: 10, right: 20, left: 6, bottom: 5 }}>
        <defs><linearGradient id="flux" x1="0" x2="0" y1="0" y2="1"><stop stopColor="#6da9ff" stopOpacity=".45" /><stop offset="1" stopColor="#6da9ff" stopOpacity="0" /></linearGradient></defs>
        <CartesianGrid strokeDasharray="3 3" stroke="#233044" />
        <XAxis dataKey="time" minTickGap={50} />
        <YAxis />
        <Tooltip {...darkTooltip} />
        <Legend />
        <Area dataKey="solexs" name="SoLEXS flux" stroke="#6da9ff" fill="url(#flux)" dot={false} />
        <Area dataKey="helios" name="HEL1OS flux" stroke="#ffd06b" fill="transparent" dot={false} />
      </AreaChart>
    </ResponsiveContainer>
  ) : <Empty>No real telemetry is available for this view.</Empty>
}

function NowcastSignalChart({ data, events, signal, label, color }) {
  const markers = useMemo(() => {
    if (!data.length || !events.length) return []
    const rowTimes = data.map((r) => toUtcMs(r.timestamp))
    const mapped = events.map((event) => {
      const target = toUtcMs(event.peak_time)
      let bestIdx = 0
      let bestDiff = Infinity
      for (let i = 0; i < rowTimes.length; i += 1) {
        const diff = Math.abs(rowTimes[i] - target)
        if (diff < bestDiff) {
          bestDiff = diff
          bestIdx = i
        }
      }
      return { id: event.event_id, x: data[bestIdx].timestamp, idx: bestIdx }
    }).sort((a, b) => a.idx - b.idx)

    let lastLabelIdx = -Infinity
    const minSpacing = Math.max(25, Math.floor(data.length * 0.08))
    return mapped.map((m) => {
      const nearRight = m.idx >= data.length * 0.85
      const showLabel = (m.idx - lastLabelIdx) >= minSpacing || mapped.length <= 4
      if (showLabel) lastLabelIdx = m.idx
      return { ...m, showLabel, nearRight }
    })
  }, [data, events])

  return data.length ? (
    <ResponsiveContainer width="100%" height={260}>
      <LineChart data={data} margin={{ top: 24, right: 42, left: 6, bottom: 5 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#233044" />
        <XAxis dataKey="timestamp" tickFormatter={(item) => String(item).slice(5, 16)} minTickGap={75} />
        <YAxis />
        <Tooltip {...darkTooltip} labelFormatter={when} />
        <Line dataKey={signal} name={label} stroke={color} dot={false} />
        {markers.map((m) => (
          <ReferenceLine
            key={m.id}
            x={m.x}
            stroke="#ff8b6b"
            strokeDasharray="3 3"
            label={m.showLabel ? {
              value: 'peak',
              position: m.nearRight ? 'insideTopLeft' : 'top',
              fill: '#ff977e',
              fontSize: 10,
            } : undefined}
          />
        ))}
      </LineChart>
    </ResponsiveContainer>
  ) : <Empty>No real telemetry is available for this view.</Empty>
}

function LiveReplayChart({ data }) {
  return data.length ? (
    <ResponsiveContainer width="100%" height={270}>
      <LineChart data={data} margin={{ top: 10, right: 20, left: 6, bottom: 5 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#233044" />
        <XAxis dataKey="time" minTickGap={55} />
        <YAxis />
        <Tooltip {...darkTooltip} labelFormatter={when} />
        <Legend />
        <Line dataKey="solexs_flux" name="SoLEXS flux" stroke="#6da9ff" dot={false} />
        <Line dataKey="solexs_background" name="SoLEXS background" stroke="#6da9ff" strokeDasharray="4 4" dot={false} />
        <Line dataKey="solexs_threshold" name="SoLEXS threshold" stroke="#ff8b6b" strokeDasharray="2 4" dot={false} />
        <Line dataKey="hel1os_flux" name="HEL1OS flux" stroke="#ffd06b" dot={false} />
        <Line dataKey="helios_background" name="HEL1OS background" stroke="#ffd06b" strokeDasharray="4 4" dot={false} />
        <Line dataKey="hel1os_threshold" name="HEL1OS threshold" stroke="#f6a8ff" strokeDasharray="2 4" dot={false} />
      </LineChart>
    </ResponsiveContainer>
  ) : <Empty>Press JUMP TO REAL FLARE EVENT or START</Empty>
}

function LiveAlert({ replay }) { const master = replay?.master; const active = replay?.solexs?.active_event || replay?.helios?.active_event; return <div className={`live-alert ${master?.state !== 'NORMAL' ? 'active' : ''}`}><b>{master?.state === 'NORMAL' ? 'No active flare nowcast' : master?.state || 'Waiting for telemetry'}</b><p>{master?.source ? `Detection source: ${master.source}` : 'No causal trigger has occurred in the replay yet.'}</p>{active ? <div className="facts"><span>Trigger time <b>{when(active.trigger_time)}</b></span><span>Peak so far <b>{value(active.peak_so_far)}</b></span><span>Duration so far <b>{active.duration_so_far_seconds || 0} s</b></span><span>Confidence <b>{pct(active.confidence)}</b></span></div> : <p className="muted">Peak and end are intentionally unavailable until a real replay event develops and recovers.</p>}<p className="muted">GOES class: not calibrated.</p></div> }
function Matrix({ label, value: display, tone = '' }) { return <div className={`matrix-cell ${tone}`}><span>{label}</span><b>{nf.format(display || 0)}</b></div> }

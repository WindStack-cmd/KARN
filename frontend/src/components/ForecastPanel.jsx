import { useCallback, useEffect, useMemo, useState } from 'react'
import { CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../lib/api'

const fmtNum = (val, digits = 3) => (val === null || val === undefined || Number.isNaN(Number(val))) ? '—' : Number(val).toFixed(digits)
const fmtTime = (t) => t ? String(t).replace('T', ' ').slice(0, 19) : '—'
const darkTooltip = {
  contentStyle: { backgroundColor: '#0f1b2d', border: '1px solid #355174', borderRadius: 6, color: '#eaf1ff' },
  labelStyle: { color: '#9ed0ff', fontWeight: 600 },
  itemStyle: { color: '#eaf1ff' },
}

export default function ForecastPanel() {
  const [status, setStatus] = useState(null)
  const [backtest, setBacktest] = useState(null)
  const [colabRef, setColabRef] = useState(null)
  const [windowType, setWindowType] = useState('latest')
  const [windowData, setWindowData] = useState(null)
  const [prediction, setPrediction] = useState(null)
  const [error, setError] = useState('')
  const [loadingStatus, setLoadingStatus] = useState(true)
  const [loadingRun, setLoadingRun] = useState(false)
  const [metaTick, setMetaTick] = useState(0)

  const retryMetadata = useCallback(() => {
    setLoadingStatus(true)
    setError('')
    setMetaTick((t) => t + 1)
  }, [])

  useEffect(() => {
    let active = true
    Promise.allSettled([
      api.get('/forecast/status'),
      api.get('/forecast/backtest'),
      api.get('/experiments/summary'),
    ]).then(([statusRes, backtestRes, expRes]) => {
      if (!active) return
      if (statusRes.status === 'fulfilled') {
        setStatus(statusRes.value.data)
      } else {
        setError(statusRes.reason?.response?.data?.detail || 'Unable to load forecast status')
      }
      if (backtestRes.status === 'fulfilled') {
        setBacktest(backtestRes.value.data)
      }
      if (expRes.status === 'fulfilled') {
        const refData = expRes.value.data?.artifacts?.current_reference?.data
        setColabRef(refData?.current_snapshots?.colab_ridge_metadata || null)
      }
      setLoadingStatus(false)
    })
    return () => { active = false }
  }, [metaTick])

  const executeForecast = useCallback(async (selectedWindow) => {
    setLoadingRun(true)
    setError('')
    setPrediction(null)
    try {
      const { data } = await api.get(`/forecast/observations?window=${selectedWindow}`)
      const observations = data.observations || []
      if (observations.length !== 600) {
        throw new Error('The backend did not provide exactly 600 observations.')
      }
      setWindowData(data)
      const response = await api.post('/forecast/prediction', { observations })
      setPrediction(response.data)
    } catch (e) {
      setError(e.response?.data?.detail || e.message || 'Unable to run forecast')
    } finally {
      setLoadingRun(false)
    }
  }, [])

  useEffect(() => {
    if (!status?.model_available) return undefined
    let active = true
    api.get(`/forecast/observations?window=${windowType}`)
      .then(({ data }) => {
        if (!active) return null
        const observations = data.observations || []
        if (observations.length !== 600) {
          throw new Error('The backend did not provide exactly 600 observations.')
        }
        setWindowData(data)
        return api.post('/forecast/prediction', { observations })
      })
      .then((response) => {
        if (active && response) {
          setError('')
          setPrediction(response.data)
        }
      })
      .catch((e) => {
        if (active) setError(e.response?.data?.detail || e.message || 'Unable to run forecast')
      })
    return () => { active = false }
  }, [status?.model_available, windowType])

  const observations = useMemo(() => windowData?.observations || [], [windowData])
  const lastObs = observations.length ? observations[observations.length - 1] : null
  const persistenceValue = lastObs ? Number(lastObs.solexs_flux) : null
  const ridgeValue = prediction ? Number(prediction.prediction) : null
  const delta = (ridgeValue !== null && persistenceValue !== null) ? (ridgeValue - persistenceValue) : null

  const chartData = useMemo(() => {
    if (!observations.length) return []
    const stride = 5
    const sampled = observations.filter((_, idx) => idx % stride === 0 || idx === observations.length - 1)
    const points = sampled.map((row, idx) => {
      const isLast = idx === sampled.length - 1
      const val = Number(row.solexs_flux)
      return {
        time: fmtTime(row.timestamp).slice(11, 19),
        fullTime: fmtTime(row.timestamp),
        observed: val,
        ridgeLine: isLast ? val : null,
        persistenceLine: isLast ? val : null,
      }
    })
    if (prediction && windowData?.target_timestamp) {
      points.push({
        time: `${fmtTime(windowData.target_timestamp).slice(11, 19)} (+120s)`,
        fullTime: `${fmtTime(windowData.target_timestamp)} (target t+120s)`,
        observed: null,
        ridgeLine: Number(prediction.prediction),
        persistenceLine: persistenceValue,
      })
    }
    return points
  }, [observations, prediction, windowData, persistenceValue])

  const parquetOverall = backtest?.solexs_parquet?.all_dates?.overall
  const parquetQuiet = backtest?.solexs_parquet?.all_dates?.quiet_windows
  const parquetFlare = backtest?.solexs_parquet?.all_dates?.flare_active_windows
  const pairedOverall = backtest?.paired_fits_days?.overall
  const pairedQuiet = backtest?.paired_fits_days?.quiet_windows
  const pairedFlare = backtest?.paired_fits_days?.flare_active_windows
  const colabTrainDates = colabRef?.training_dates?.join(', ') || '2026-05-08, 2026-05-09'
  const colabR2 = colabRef?.metrics?.ridge?.R2

  return (
    <div className="forecast-panel">
      <section className="card">
        <div className="card-title">Forecast Model Status & Provenance</div>
        <p className="muted">
          <b>Provenance:</b> Ridge Regression, {status?.horizon_seconds ?? 120}s ahead, input: {status?.required_observations ?? 600}s COUNTS (<code>{status?.feature || 'solexs_flux'}</code>, {status?.units || 'counts/s'}).
        </p>
        {loadingStatus && <p className="muted">Checking forecast model availability…</p>}
        {error && (
          <div>
            <p className="inline-error">{error}</p>
            <button type="button" className="action-btn" onClick={retryMetadata} style={{ marginTop: 10 }}>
              Retry
            </button>
          </div>
        )}
        {status && (
          <div className="metrics-grid">
            <div className="metric">
              <span>Model name</span>
              <strong>{status.model_name || 'Ridge regression forecast'}</strong>
            </div>
            <div className="metric good">
              <span>Availability</span>
              <strong>{status.model_available ? 'Available' : 'Not installed'}</strong>
            </div>
            <div className="metric">
              <span>Required observations</span>
              <strong>{status.required_observations}</strong>
            </div>
            <div className="metric">
              <span>Horizon</span>
              <strong>{status.horizon_seconds} s</strong>
            </div>
            <div className="metric">
              <span>Input feature</span>
              <strong>{status.feature || 'solexs_flux'}</strong>
            </div>
            <div className="metric">
              <span>Units</span>
              <strong>{status.units || 'counts/s'}</strong>
            </div>
          </div>
        )}
        {status && !status.model_available && (
          <p className="muted">Forecast model not installed – predictions unavailable.</p>
        )}

        <div className="forecast-controls">
          <label>
            Telemetry window
            <select
              value={windowType}
              onChange={(e) => setWindowType(e.target.value)}
              disabled={loadingRun}
            >
              <option value="latest">Latest contiguous window (2026-08-01)</option>
              <option value="flare">Flare-active sample window (2026-07-30 peak)</option>
            </select>
          </label>
          <button
            type="button"
            className="action-btn primary"
            onClick={() => executeForecast(windowType)}
            disabled={loadingRun || !status?.model_available}
          >
            {loadingRun ? 'Running forecast…' : 'Run Forecast'}
          </button>
        </div>
      </section>

      <section className="card">
        <div className="card-title">600s Input Telemetry & 120s-Ahead Forecast</div>
        {!chartData.length && !loadingRun && (
          <div className="empty">No forecast window loaded yet. Click Run Forecast to evaluate a 600s COUNTS window.</div>
        )}
        {loadingRun && <div className="empty">Loading 600 observations and computing Ridge 120s forecast…</div>}
        {chartData.length > 0 && !loadingRun && (
          <>
            <ResponsiveContainer width="100%" height={305}>
              <LineChart data={chartData} margin={{ top: 26, right: 40, left: 8, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#233044" />
                <XAxis dataKey="time" minTickGap={45} />
                <YAxis />
                <Tooltip
                  {...darkTooltip}
                  cursor={{ stroke: '#4e6b92', strokeDasharray: '3 3' }}
                  labelFormatter={(_, payload) => payload?.[0]?.payload?.fullTime || ''}
                />
                <Legend />
                <ReferenceLine
                  x={chartData[chartData.length - 2]?.time}
                  stroke="#4e6b92"
                  strokeDasharray="3 3"
                  label={{ value: 't (now)', position: 'top', fill: '#9eb8db', fontSize: 11 }}
                />
                <Line dataKey="observed" name="Observed SoLEXS COUNTS (counts/s)" stroke="#6da9ff" dot={false} connectNulls={false} />
                <Line dataKey="ridgeLine" name="Ridge forecast (t + 120s)" stroke="#ff8b6b" strokeDasharray="5 4" dot={{ r: 5 }} connectNulls />
                <Line dataKey="persistenceLine" name="Persistence baseline y(t)" stroke="#ffd06b" strokeDasharray="3 3" dot={{ r: 4 }} connectNulls />
              </LineChart>
            </ResponsiveContainer>
            <div className="facts">
              <span>Input start <b>{fmtTime(windowData?.window_start)}</b></span>
              <span>Input end (t) <b>{fmtTime(windowData?.window_end)}</b></span>
              <span>Forecast target (t+120s) <b>{fmtTime(windowData?.target_timestamp)}</b></span>
              <span>Window source <b>{windowData?.source || windowType}</b></span>
            </div>
          </>
        )}
      </section>

      {prediction && (
        <section className="card">
          <div className="card-title">Persistence vs. Ridge Comparison</div>
          <div className="metrics-grid cols-3">
            <div className="metric">
              <span>Latest observed y(t) (Persistence)</span>
              <strong>{fmtNum(persistenceValue, 3)}</strong>
              <small>counts/s at input end</small>
            </div>
            <div className="metric good">
              <span>Predicted SoLEXS count rate (counts/s)</span>
              <strong>{fmtNum(ridgeValue, 3)}</strong>
              <small>Ridge forecast at t + {prediction.lead_seconds}s</small>
            </div>
            <div className="metric warn">
              <span>Delta (Ridge − Persistence)</span>
              <strong>{delta !== null ? `${delta >= 0 ? '+' : ''}${fmtNum(delta, 3)}` : '—'}</strong>
              <small>counts/s change over {prediction.lead_seconds}s</small>
            </div>
          </div>
        </section>
      )}

      <section className="card">
        <div className="card-title">Local Sanity Backtest Metrics (results/forecast_backtest.json)</div>
        {backtest ? (
          <>
            <p className="muted">
              <b>Honest Findings:</b> Ridge beats Persistence on quiet windows (MAE <b>{fmtNum(parquetQuiet?.ridge?.mae, 2)} vs {fmtNum(parquetQuiet?.persistence?.mae, 2)}</b> counts/s on the {backtest.solexs_parquet?.dates_total ?? 25}-day Parquet; <b>{fmtNum(pairedQuiet?.ridge?.mae, 2)} vs {fmtNum(pairedQuiet?.persistence?.mae, 2)}</b> counts/s on the paired FITS days) and across the {backtest.solexs_parquet?.dates_total ?? 25}-day Parquet flare-active slice (<b>{fmtNum(parquetFlare?.ridge?.mae, 2)} vs {fmtNum(parquetFlare?.persistence?.mae, 2)}</b> counts/s), <b>while Persistence is lower-error on sharp flare-active segments of the paired FITS days (MAE {fmtNum(pairedFlare?.persistence?.mae, 2)} vs {fmtNum(pairedFlare?.ridge?.mae, 2)} counts/s)</b>. The {backtest.solexs_parquet?.dates_total ?? 25}-day parquet covers different dates ({backtest.solexs_parquet?.date_range?.join(' to ') || '2025-09-01 to 2025-10-03'}) than the Colab training window ({colabTrainDates}), so this is date-disjoint, but labeled a <i>local sanity backtest</i> (not an independent test) because Colab raw archives live outside the repo.{colabR2 !== undefined ? ` Colab handoff metrics (R² ${fmtNum(colabR2, 4)}) are inherited.` : ''}
            </p>
            <div className="table-wrap">
              <table className="metrics-table">
                <thead>
                  <tr>
                    <th>Dataset / Slice</th>
                    <th>Windows</th>
                    <th>Persistence MAE / RMSE / R²</th>
                    <th>Ridge MAE / RMSE / R²</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td>SoLEXS Parquet ({backtest.solexs_parquet?.dates_total ?? 25} days, Overall)</td>
                    <td>{parquetOverall?.ridge?.count?.toLocaleString() ?? '—'}</td>
                    <td>{fmtNum(parquetOverall?.persistence?.mae, 2)} / {fmtNum(parquetOverall?.persistence?.rmse, 2)} / {fmtNum(parquetOverall?.persistence?.r2, 4)}</td>
                    <td><b>{fmtNum(parquetOverall?.ridge?.mae, 2)} / {fmtNum(parquetOverall?.ridge?.rmse, 2)} / {fmtNum(parquetOverall?.ridge?.r2, 4)}</b></td>
                  </tr>
                  <tr>
                    <td>SoLEXS Parquet — Quiet windows</td>
                    <td>{parquetQuiet?.ridge?.count?.toLocaleString() ?? '—'}</td>
                    <td>{fmtNum(parquetQuiet?.persistence?.mae, 2)} / {fmtNum(parquetQuiet?.persistence?.rmse, 2)} / {fmtNum(parquetQuiet?.persistence?.r2, 4)}</td>
                    <td><b>{fmtNum(parquetQuiet?.ridge?.mae, 2)} / {fmtNum(parquetQuiet?.ridge?.rmse, 2)} / {fmtNum(parquetQuiet?.ridge?.r2, 4)}</b></td>
                  </tr>
                  <tr>
                    <td>SoLEXS Parquet — Flare-active windows</td>
                    <td>{parquetFlare?.ridge?.count?.toLocaleString() ?? '—'}</td>
                    <td>{fmtNum(parquetFlare?.persistence?.mae, 2)} / {fmtNum(parquetFlare?.persistence?.rmse, 2)} / {fmtNum(parquetFlare?.persistence?.r2, 4)}</td>
                    <td><b>{fmtNum(parquetFlare?.ridge?.mae, 2)} / {fmtNum(parquetFlare?.ridge?.rmse, 2)} / {fmtNum(parquetFlare?.ridge?.r2, 4)}</b></td>
                  </tr>
                  <tr>
                    <td>Paired FITS days (2026-07-30 & 08-01)</td>
                    <td>{pairedOverall?.ridge?.count?.toLocaleString() ?? '—'}</td>
                    <td><b>{fmtNum(pairedOverall?.persistence?.mae, 2)} / {fmtNum(pairedOverall?.persistence?.rmse, 2)} / {fmtNum(pairedOverall?.persistence?.r2, 4)}</b></td>
                    <td>{fmtNum(pairedOverall?.ridge?.mae, 2)} / {fmtNum(pairedOverall?.ridge?.rmse, 2)} / {fmtNum(pairedOverall?.ridge?.r2, 4)}</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </>
        ) : (
          <p className="muted">Local backtest metrics unavailable; run <code>python ml/backtest_forecast.py</code> to generate <code>results/forecast_backtest.json</code>.</p>
        )}
      </section>
    </div>
  )
}

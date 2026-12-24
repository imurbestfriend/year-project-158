import { useState, useEffect, useEffectEvent } from 'react'
import { type Run, type Curve, fetchRuns, fetchCurves } from './lab'
import { preferred } from '../lib/research'

export function useResearch(page: string) {
  const [runs, setRuns] = useState<Run[]>([]),
    [curves, setCurves] = useState<Curve[]>([]),
    [selected, setSelected] = useState<string[]>([])
  const [curveError, setCurveError] = useState(false)
  const [error, setError] = useState(false),
    [busy, setBusy] = useState(true),
    [date, setDate] = useState('')
  const [revision, setRevision] = useState(0)
  const refresh = () => setRevision((n) => n + 1)
  const overview = page === 'overview'
  const inference = page === 'inference'
  const hasCatalog = useEffectEvent(() => Boolean(date))

  // The sidebar needs the MLflow link even on a direct visit to inference.
  const applyRuns = useEffectEvent((data: Run[]) => {
    if (!data.length) setSelected([])
    else if (!runs.length && page === 'compare') setSelected(preferred(data))
    setRuns(data)
    setDate(new Date().toLocaleTimeString('ru', { hour: '2-digit', minute: '2-digit' }))
    setError(false)
  })

  useEffect(() => {
    if (inference && hasCatalog()) {
      setBusy(false)
      return
    }
    let active = true
    setBusy(true)
    fetchRuns()
      .then((data) => {
        if (!Array.isArray(data)) throw Error()
        if (active) applyRuns(data)
      })
      .catch(() => {
        if (active) setError(true)
      })
      .finally(() => {
        if (active) setBusy(false)
      })
    return () => {
      active = false
    }
  }, [revision, inference])

  useEffect(() => {
    if (!overview) return
    let active = true
    fetchCurves()
      .then((data) => {
        if (!active) return
        setCurves(data)
        setCurveError(false)
      })
      .catch(() => {
        if (active) setCurveError(true)
      })
    return () => {
      active = false
    }
  }, [overview, revision])

  const poll = useEffectEvent(() => {
    if (!document.hidden && !busy) refresh()
  })
  useEffect(() => {
    if (inference) return
    const timer = setInterval(poll, 120000)
    return () => window.clearInterval(timer)
  }, [inference])

  return { runs, curves, selected, setSelected, curveError, error, busy, date, refresh }
}

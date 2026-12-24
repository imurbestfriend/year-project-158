import { useState, useEffect, useEffectEvent } from 'react'
import { type Run, type Curve, fetchRuns, fetchCurves } from './lab'
import { preferred } from '../lib/research'

export function useResearch() {
  const [runs, setRuns] = useState<Run[]>([]),
    [curves, setCurves] = useState<Curve[]>([]),
    [selected, setSelected] = useState<string[]>([])
  const [curveError, setCurveError] = useState(false)
  const [error, setError] = useState(false),
    [busy, setBusy] = useState(true),
    [date, setDate] = useState('')
  async function refresh() {
    setBusy(true)
    try {
      const [data, lines] = await Promise.all([fetchRuns(), fetchCurves().catch(() => null)])
      if (!Array.isArray(data)) throw Error()
      if (!data.length) setSelected([])
      else if (!runs.length && location.hash === '#compare') setSelected(preferred(data))
      setRuns(data)
      setCurveError(!lines)
      if (lines) setCurves(lines)
      setDate(new Date().toLocaleTimeString('ru', { hour: '2-digit', minute: '2-digit' }))
      setError(false)
    } catch {
      setError(true)
    } finally {
      setBusy(false)
    }
  }
  useEffect(() => {
    void refresh()
  }, [])
  const poll = useEffectEvent(() => {
    if (!document.hidden && !busy) void refresh()
  })
  useEffect(() => {
    const timer = setInterval(() => poll(), 120000)
    return () => clearInterval(timer)
  }, [])

  return { runs, curves, selected, setSelected, curveError, error, busy, date, refresh }
}

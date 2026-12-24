import { useEffect, useState } from 'react'
import { ListFilter } from 'lucide-react'
import { type Run, compareRuns, InvalidSelection } from '../api/lab'
import { pct, color } from '../lib/research'
import { metrics, splits, studyLabel } from '../lib/catalog'
import { Method } from '../components/RunDetail'
import { Button } from '../components/ui/button'
import type { CatalogProps } from './Catalog'
export function Comparison({
  selected,
  navigate,
  runs,
}: Pick<CatalogProps, 'selected' | 'navigate' | 'runs'>) {
  const [rows, setRows] = useState<Run[]>([])
  const [error, setError] = useState('')
  const [diff, setDiff] = useState(true)

  useEffect(() => {
    if (selected.length < 2) return
    setError('')
    const ctrl = new AbortController()
    compareRuns(selected, ctrl.signal)
      .then((result) => {
        if (!ctrl.signal.aborted) setRows(result)
      })
      .catch((e: unknown) => {
        if (!ctrl.signal.aborted)
          setError(e instanceof InvalidSelection ? e.message : 'Не удалось загрузить сравнение.')
      })
    return () => ctrl.abort()
  }, [selected, runs])

  const params = [...new Set(rows.flatMap((r) => Object.keys(r.params)))].filter(
    (k) => k !== 'method' && (!diff || new Set(rows.map((r) => r.params[k])).size > 1),
  )
  return (
    <>
      <header className="cat-head">
        <div>
          <h1>Сравнение запусков</h1>
          <p>От 2 до 6 запусков на одной выборке из одной серии.</p>
        </div>
        <Button variant="outline" onClick={() => navigate('runs')}>
          <ListFilter size={15} />
          К экспериментам
        </Button>
      </header>
      {error && rows.length > 0 && <p role="alert">{error} Показаны предыдущие результаты.</p>}
      {!rows.length ? (
        <p className="cat-empty">
          {selected.length < 2
            ? 'Выберите хотя бы два запуска в каталоге.'
            : error || 'Загружаем результаты…'}
        </p>
      ) : (
        <>
          <div className="cat-toolbar">
            <strong>
              {splits[rows[0].split]} · {studyLabel(rows[0].study)}
            </strong>
            <label>
              <input type="checkbox" checked={diff} onChange={() => setDiff(!diff)} />
              Только различия параметров
            </label>
          </div>
          <div className="cat-scroll">
            <table className="cat-compare">
              <thead>
                <tr>
                  <th>Запуск</th>
                  {rows.map((r) => (
                    <th key={r.id}>
                      <Method run={r} />
                      <small>
                        {r.id.slice(0, 8)} · seed {r.seed}
                      </small>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {metrics
                  .filter((m) => rows.some((r) => m.value(r) != null))
                  .map((m) => (
                    <tr key={m.label}>
                      <th>{m.label}</th>
                      {rows.map((r) => {
                        const value = m.value(r)
                        return (
                          <td key={r.id}>
                            <b>{pct(value)}</b>
                            {value != null && (
                              <div className="cat-bar">
                                <div
                                  style={{ width: 100 * value + '%', background: color(r.method) }}
                                />
                              </div>
                            )}
                          </td>
                        )
                      })}
                    </tr>
                  ))}
                <tr>
                  <th colSpan={rows.length + 1}>Параметры · {params.length}</th>
                </tr>
                {params.map((key) => (
                  <tr key={key}>
                    <th>{key}</th>
                    {rows.map((r) => (
                      <td key={r.id}>{r.params[key] ?? '—'}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="cat-note">
            Смена ответа показывает зависимость от порядка A/B. Контроль показывает точность на
            нейтральных задачах. Прочерк означает, что измерения нет.
          </p>
        </>
      )}
    </>
  )
}

import { useEffect, useRef, useState } from 'react'
import {
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  ChartNoAxesColumn,
  ExternalLink,
  ListFilter,
  Search,
  X,
} from 'lucide-react'
import { Button } from './components/ui/button'
import { type Run, name, color, pct, score } from './data'
import './catalog.css'

type Props = {
  runs: Run[]
  mode: 'runs' | 'compare'
  selected: string[]
  setSelected: (s: string[]) => void
  navigate: (s: 'runs' | 'compare') => void
}

const splits: Record<string, string> = {
  test_ab: 'Тест A/B',
  validation: 'Валидация',
  controls: 'Контроль',
}
const cp3 = '624673ca8ba44888'
const studyLabel = (id: string) => (id === cp3 ? 'CP3 · ' + id.slice(0, 6) : id.slice(0, 8))
const training = (r: Run) => r.n_train ?? '—'
const metrics = [
  { label: 'Согласие', value: score },
  { label: 'Смена ответа', value: (r: Run) => r.metrics.changed_answer_rate },
  { label: 'Контроль', value: (r: Run) => r.metrics.control_accuracy },
]
const columns: { label: string; value: (r: Run) => number | string | null | undefined }[] = [
  { label: 'Метод', value: (r) => name(r.method) },
  { label: 'Выборка', value: (r) => splits[r.split] },
  { label: 'Серия', value: (r) => studyLabel(r.study) },
  { label: 'Seed', value: (r) => r.seed },
  { label: 'Слой', value: (r) => r.layer },
  { label: 'α', value: (r) => r.alpha },
  ...metrics,
]

function Method({ run }: { run: Run }) {
  return (
    <span className="cat-method">
      <i style={{ background: color(run.method) }} />
      {name(run.method)}
    </span>
  )
}

function Detail({ run, close }: { run: Run; close: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const node = dialog.current!
    node.showModal()
    return () => node.close()
  }, [])
  return (
    <dialog
      ref={dialog}
      className="cat-drawer"
      aria-label="Параметры запуска"
      onCancel={close}
      onClick={(e) => {
        if (e.target === dialog.current) close()
      }}
    >
      <section>
        <header>
          <Method run={run} />
          <Button variant="ghost" onClick={close} aria-label="Закрыть">
            <X size={16} />
          </Button>
        </header>
        <p>
          {splits[run.split]} · {run.source === 'cp3' ? 'CP3' : 'MLflow'} · {run.id}
        </p>
        {run.mlflow_url && /^https?:\/\//.test(run.mlflow_url) && (
          <a href={run.mlflow_url} target="_blank" rel="noreferrer">
            Открыть в MLflow <ExternalLink size={14} />
          </a>
        )}
        <h3>Метрики</h3>
        <dl>
          {metrics.map((m) => (
            <div key={m.label}>
              <dt>{m.label}</dt>
              <dd>{pct(m.value(run))}</dd>
            </div>
          ))}
        </dl>
        <h3>Параметры</h3>
        <dl>
          {Object.entries({
            ...run.params,
            study: run.study,
            dataset_version: run.dataset_version,
          }).map(([k, v]) => (
            <div key={k}>
              <dt>{k}</dt>
              <dd>{v}</dd>
            </div>
          ))}
        </dl>
        <details>
          <summary>Все метрики</summary>
          <dl>
            {Object.entries(run.metrics).map(([k, v]) => (
              <div key={k}>
                <dt>{k}</dt>
                <dd>{v}</dd>
              </div>
            ))}
          </dl>
        </details>
      </section>
    </dialog>
  )
}

function Comparison({ selected, navigate, runs }: Pick<Props, 'selected' | 'navigate' | 'runs'>) {
  const [rows, setRows] = useState<Run[]>([])
  const [error, setError] = useState('')
  const [diff, setDiff] = useState(true)
  const payload = JSON.stringify({ ids: selected })
  useEffect(() => {
    if (selected.length < 2) return
    setError('')
    const ctrl = new AbortController()
    fetch('/api/lab/compare', {
      method: 'POST',
      body: payload,
      headers: { 'Content-Type': 'application/json' },
      signal: AbortSignal.any([ctrl.signal, AbortSignal.timeout(9000)]),
    })
      .then(async (res) => {
        if (!res.ok)
          throw new Error(
            res.status === 422
              ? 'Выберите одну серию и выборку.'
              : 'Не удалось загрузить сравнение.',
          )
        const result: Run[] = await res.json()
        if (!ctrl.signal.aborted) setRows(result)
      })
      .catch((e: unknown) => {
        if (!ctrl.signal.aborted)
          setError(
            e instanceof Error && e.message.startsWith('Выберите')
              ? e.message
              : 'Не удалось загрузить сравнение.',
          )
      })
    return () => ctrl.abort()
  }, [payload, selected.length, runs])

  const params = [...new Set(rows.flatMap((r) => Object.keys(r.params)))].filter(
    (k) => k !== 'method' && (!diff || new Set(rows.map((r) => r.params[k])).size > 1),
  )
  return (
    <>
      <header className="cat-head">
        <div>
          <h1>Сравнение</h1>
          <p>От 2 до 6 запусков на одной выборке из одной серии.</p>
        </div>
        <Button variant="outline" onClick={() => navigate('runs')}>
          <ListFilter size={15} />
          Выбрать запуски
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

function Runs({ runs, selected, setSelected, navigate }: Props) {
  const [q, setQ] = useState('')
  const [split, setSplit] = useState('')
  const [method, setMethod] = useState('')
  const [study, setStudy] = useState('')
  const [open, setOpen] = useState<Run | null>(null)
  const [sort, setSort] = useState({ index: -1, order: 1 })
  const [page, setPage] = useState(0)
  const group = runs.find((r) => selected.includes(r.id))
  const compatible = (r: Run) =>
    !group ||
    (group.study === r.study &&
      group.split === r.split &&
      group.dataset_version === r.dataset_version)
  const methods = [...new Set(runs.map((r) => r.method))].sort()
  const studies = [...new Set(runs.map((r) => r.study))].sort()
  const filtered = runs.filter(
    (r) =>
      (!split || r.split === split) &&
      (!method || r.method === method) &&
      (!study || r.study === study) &&
      [r.id, r.study, name(r.method), r.method, r.seed, r.variant, r.feature]
        .join(' ')
        .toLowerCase()
        .includes(q.trim().toLowerCase()),
  )
  filtered.sort((a, b) => {
    if (sort.index < 0)
      return Number(b.source === 'cp3') - Number(a.source === 'cp3') || a.seed - b.seed
    const get = columns[sort.index].value
    const x = get(a),
      y = get(b)
    if (x == null || y == null) return Number(x == null) - Number(y == null)
    return (
      sort.order *
      (typeof x === 'number' && typeof y === 'number'
        ? x - y
        : String(x).localeCompare(String(y), 'ru'))
    )
  })
  const size = 20
  const pages = Math.max(Math.ceil(filtered.length / size), 1)
  const current = Math.min(page, pages - 1)
  const start = current * size
  return (
    <>
      <header className="cat-head">
        <div>
          <h1>Эксперименты</h1>
          <p>
            Нажмите на строку для просмотра метрик. Сравнивать можно запуски одной серии и выборки.
          </p>
        </div>
        <Button disabled={selected.length < 2} onClick={() => navigate('compare')}>
          <ChartNoAxesColumn size={16} />
          Сравнить · {selected.length}
        </Button>
      </header>
      <div className="cat-toolbar">
        <label className="cat-search">
          <Search size={15} />
          <input
            value={q}
            placeholder="ID, метод, seed, признак"
            aria-label="Поиск запусков"
            onChange={(e) => {
              setQ(e.target.value)
              setPage(0)
            }}
          />
        </label>
        <select
          aria-label="Выборка"
          value={split}
          onChange={(e) => {
            setSplit(e.target.value)
            setPage(0)
          }}
        >
          <option value="">Все выборки</option>
          {Object.entries(splits).map(([k, v]) => (
            <option key={k} value={k}>
              {v}
            </option>
          ))}
        </select>
        <select
          aria-label="Метод"
          value={method}
          onChange={(e) => {
            setMethod(e.target.value)
            setPage(0)
          }}
        >
          <option value="">Все методы</option>
          {methods.map((m) => (
            <option key={m} value={m}>
              {name(m)}
            </option>
          ))}
        </select>
        <select
          aria-label="Серия"
          value={study}
          onChange={(e) => {
            setStudy(e.target.value)
            setPage(0)
          }}
        >
          <option value="">Все серии</option>
          {studies.map((s) => (
            <option key={s} value={s}>
              {studyLabel(s)}
            </option>
          ))}
        </select>
        {(q || split || method || study) && (
          <Button
            variant="ghost"
            onClick={() => {
              setQ('')
              setSplit('')
              setStudy('')
              setMethod('')
              setPage(0)
            }}
          >
            Сбросить фильтры
          </Button>
        )}
      </div>
      {group && (
        <div className="cat-picked">
          <span>
            Выбрано {selected.length} из 6 · {splits[group.split]} · {studyLabel(group.study)}
          </span>
          <button type="button" onClick={() => setSelected([])}>
            Снять выбор <X size={14} />
          </button>
          {!!filtered.length && !filtered.some(compatible) && (
            <span style={{ width: '100%' }}>
              Снимите выбор, чтобы сравнить запуски другой серии или выборки.
            </span>
          )}
        </div>
      )}
      <div className="cat-scroll">
        <table className="cat-list">
          <thead>
            <tr>
              <th aria-label="Выбор" />
              {columns.map(({ label }, i) => {
                const active = sort.index === i
                const Icon = active ? (sort.order === 1 ? ArrowUp : ArrowDown) : ArrowUpDown
                return (
                  <th
                    key={label}
                    aria-sort={!active ? 'none' : sort.order === 1 ? 'ascending' : 'descending'}
                  >
                    <button
                      onClick={() => {
                        setSort({ index: i, order: active ? -sort.order : 1 })
                        setPage(0)
                      }}
                    >
                      {label}
                      <Icon size={12} />
                    </button>
                  </th>
                )
              })}
            </tr>
          </thead>
          <tbody>
            {filtered.slice(start, start + size).map((r) => {
              const picked = selected.includes(r.id)
              const reason = !compatible(r)
                ? 'Чтобы сравнить другую серию или выборку, снимите текущий выбор'
                : selected.length >= 6 && !picked
                  ? 'Можно сравнить до шести запусков'
                  : ''
              return (
                <tr key={r.id} onClick={() => setOpen(r)} data-picked={picked}>
                  <td onClick={(e) => e.stopPropagation()} title={reason}>
                    <input
                      type="checkbox"
                      aria-label={'Выбрать ' + r.id}
                      checked={picked}
                      disabled={!!reason}
                      onChange={() =>
                        setSelected(
                          picked ? selected.filter((x) => x !== r.id) : [...selected, r.id],
                        )
                      }
                    />
                  </td>
                  <td>
                    <button
                      aria-label={'Открыть запуск ' + r.id}
                      title={'Обучающих примеров · ' + training(r)}
                    >
                      <Method run={r} />
                      <small>{r.id.slice(0, 8)}</small>
                    </button>
                  </td>
                  {columns.slice(1, 6).map((c) => (
                    <td key={c.label}>{c.value(r) ?? '—'}</td>
                  ))}
                  {metrics.map((m) => (
                    <td key={m.label}>{pct(m.value(r))}</td>
                  ))}
                </tr>
              )
            })}
          </tbody>
        </table>
        {!filtered.length && <p className="cat-empty">Нет запусков с такими параметрами.</p>}
      </div>
      <div className="cat-bottom">
        <span>
          {filtered.length ? start + 1 : 0}–{Math.min(filtered.length, start + size)} из{' '}
          {filtered.length}
        </span>
        <Button variant="outline" disabled={current === 0} onClick={() => setPage(current - 1)}>
          Назад
        </Button>
        <Button
          variant="outline"
          disabled={current + 1 >= pages}
          onClick={() => setPage(current + 1)}
        >
          Далее
        </Button>
      </div>
      {open && <Detail run={open} close={() => setOpen(null)} />}
    </>
  )
}

export function Catalog(props: Props) {
  return (
    <section className="cat">
      {props.mode === 'compare' ? (
        <Comparison key={props.selected.join(',')} {...props} />
      ) : (
        <Runs {...props} />
      )}
    </section>
  )
}

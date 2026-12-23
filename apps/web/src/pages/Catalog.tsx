import { useState } from 'react'
import { ArrowDown, ArrowUp, ArrowUpDown, ChartNoAxesColumn, Search, X } from 'lucide-react'
import type { Run } from '../api/lab'
import { name, pct } from '../lib/research'
import { metrics, splits, studyLabel, training } from '../lib/catalog'
import { Method, Detail } from '../components/RunDetail'
import { Button } from '../components/ui/button'
import { Comparison } from './Comparison'
import '../styles/catalog.css'

export type CatalogProps = {
  runs: Run[]
  mode: 'runs' | 'compare'
  selected: string[]
  setSelected: (s: string[]) => void
  navigate: (s: 'runs' | 'compare') => void
}

const columns: { label: string; value: (r: Run) => number | string | null | undefined }[] = [
  { label: 'Метод', value: (r) => name(r.method) },
  { label: 'Выборка', value: (r) => splits[r.split] },
  { label: 'Серия', value: (r) => studyLabel(r.study) },
  { label: 'Seed', value: (r) => r.seed },
  { label: 'Слой', value: (r) => r.layer },
  { label: 'α', value: (r) => r.alpha },
  ...metrics,
]

function Runs({ runs, selected, setSelected, navigate }: CatalogProps) {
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

export function Catalog(props: CatalogProps) {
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

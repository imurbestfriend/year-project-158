import { useEffect, useState, useEffectEvent } from 'react'
import { createRoot } from 'react-dom/client'
import '@fontsource-variable/inter'
import {
  PanelLeft,
  LayoutDashboard,
  FlaskConical,
  Columns2,
  SlidersHorizontal,
  ArrowUpRight,
  BookOpen,
  Database,
  Code2,
  Moon,
  Sun,
  RefreshCw,
  Layers,
  ChevronRight,
  BookText,
} from 'lucide-react'
import { Button } from './components/ui/button'
import { Overview, type Curve } from './Overview'
import { Catalog } from './Catalog'
import { Playground } from './Playground'
import { type Run } from './data'
import './style.css'
const links = [
  ['overview', 'Обзор', LayoutDashboard],
  ['runs', 'Эксперименты', FlaskConical],
  ['compare', 'Сравнение', Columns2],
  ['play', 'Playground', SlidersHorizontal],
] as const
const repo = 'https://github.com/imurbestfriend/year-project-158'
const path = () => links.find((l) => l[0] === location.hash.slice(1)) ?? links[0]
const navigate = (s: string) => {
  location.hash = s
}
const preferred = (runs: Run[]) =>
  runs
    .filter((r) => r.source === 'cp3' && r.seed === 42)
    .sort((a, b) => b.method.localeCompare(a.method))
    .map((r) => r.id)
async function get<T>(key: string): Promise<T> {
  const res = await fetch('/api/lab/' + key, {
    cache: 'no-store',
    signal: AbortSignal.timeout(9000),
  })
  if (!res.ok) throw Error(res.statusText)
  return res.json()
}
function App() {
  const [[page, title], setPage] = useState(path)
  const [runs, setRuns] = useState<Run[]>([]),
    [curves, setCurves] = useState<Curve[]>([]),
    [selected, setSelected] = useState<string[]>([])
  const [curveError, setCurveError] = useState(false)
  const [error, setError] = useState(false),
    [busy, setBusy] = useState(true),
    [date, setDate] = useState('')
  const [dark, setDark] = useState(localStorage.theme === 'dark')
  const [mobile, setMobile] = useState(false),
    [collapsed, setCollapsed] = useState(false)
  async function refresh() {
    setBusy(true)
    try {
      const [data, lines] = await Promise.all([
        get<Run[]>('runs'),
        get<Curve[]>('learning-curves').catch(() => null),
      ])
      if (!Array.isArray(data) || !data.length) throw Error()
      if (!runs.length) setSelected(preferred(data))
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
    const change = () => {
      setPage(path())
      setMobile(false)
      window.scrollTo(0, 0)
    }
    window.addEventListener('hashchange', change)
    return () => window.removeEventListener('hashchange', change)
  }, [])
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
  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark)
    localStorage.theme = dark ? 'dark' : 'light'
  }, [dark])
  const tracking = runs.find((r) => r.mlflow_url?.startsWith('http'))?.mlflow_url?.split('/#/')[0]
  const external = [
    [BookText, 'Отчёт CP3', repo + '/blob/main/research/ML.ipynb'],
    [Database, 'MLflow', tracking],
    [BookOpen, 'API Docs', import.meta.env.VITE_DOCS_URL || 'http://127.0.0.1:8000/docs'],
    [Code2, 'GitHub', repo],
  ] as const
  return (
    <div className={'shell ' + (mobile ? 'opened ' : '') + (collapsed ? 'mini' : '')}>
      {mobile && (
        <button className="scrim" aria-label="Закрыть меню" onClick={() => setMobile(false)} />
      )}
      <aside className="sidebar">
        <a className="brand" href="#overview" onClick={() => setMobile(false)}>
          <div className="logo">
            <Layers size={19} />
          </div>
          Steering Lab
        </a>
        <div className="navtitle">Исследование</div>
        <nav>
          {links.map(([id, label, Icon]) => (
            <a
              href={'#' + id}
              key={id}
              onClick={() => setMobile(false)}
              aria-current={page === id ? 'page' : undefined}
            >
              <Icon />
              {label}
              {id === 'runs' && runs.length > 0 && <small>{runs.length}</small>}
            </a>
          ))}
        </nav>
        <div className="navtitle">Ресурсы</div>
        <nav>
          {external.map(([Icon, label, url]) =>
            url ? (
              <a key={label} href={url} target="_blank" rel="noreferrer">
                <Icon />
                {label}
                <ArrowUpRight className="arr" />
              </a>
            ) : null,
          )}
        </nav>
        <div className="sidefoot">
          <div className="project">158</div>
          <div>
            Проект 158<small>НИУ ВШЭ · 2026/27</small>
          </div>
        </div>
      </aside>
      <div className="workspace">
        <header className="top">
          <Button
            size="icon-sm"
            variant="ghost"
            aria-label="Навигация"
            onClick={() =>
              window.innerWidth <= 850 ? setMobile(!mobile) : setCollapsed(!collapsed)
            }
          >
            <PanelLeft />
          </Button>
          <span className="crumb">Steering Lab</span>
          <ChevronRight className="crumb" size={14} />
          <b>{title}</b>
          <div className="spacer" />
          <div className="status">
            <i style={{ background: error ? '#dc8744' : busy ? '#949ba7' : '#23b685' }} />
            {error ? 'Нет связи' : !date ? 'Загрузка' : 'Данные на ' + date}
          </div>
          <Button
            title="Обновить данные из API"
            aria-label="Обновить данные"
            variant="ghost"
            size="icon-sm"
            onClick={refresh}
            disabled={busy}
          >
            <RefreshCw className={busy ? 'animate-spin' : ''} />
          </Button>
          <div className="divider" />
          <Button
            title="Сменить тему"
            aria-label="Сменить тему"
            size="icon-sm"
            variant="ghost"
            onClick={() => setDark(!dark)}
          >
            {dark ? <Sun /> : <Moon />}
          </Button>
        </header>
        <main>
          {curveError && page === 'overview' && (
            <div className="warn">
              Не удалось обновить кривые обучения. <button onClick={refresh}>Повторить</button>
            </div>
          )}
          {error && (
            <div className="warn">
              API недоступен. {date ? 'Показаны последние загруженные данные.' : ''}{' '}
              <button onClick={refresh}>Повторить</button>
            </div>
          )}
          {!runs.length ? (
            busy && <div className="empty">Загружаем эксперименты…</div>
          ) : page === 'overview' ? (
            <Overview
              runs={runs}
              curves={curves}
              curveError={curveError}
              compare={() => {
                setSelected(preferred(runs))
                navigate('compare')
              }}
            />
          ) : page === 'play' ? (
            <Playground runs={runs} />
          ) : (
            <Catalog {...{ runs, mode: page, selected, setSelected, navigate }} />
          )}
        </main>
      </div>
    </div>
  )
}
createRoot(document.getElementById('root')!).render(<App />)

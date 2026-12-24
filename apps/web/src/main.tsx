import { useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import '@fontsource-variable/inter'
import {
  PanelLeft,
  MessageSquareText,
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
import { Overview } from './pages/Overview'
import { Catalog } from './pages/Catalog'
import { Inference } from './pages/Inference'
import { CaaSettings } from './pages/CaaSettings'
import { preferred } from './lib/research'
import { useResearch } from './api/useResearch'
import './styles/base.css'
import './styles/plots.css'
import './styles/layout.css'
const links = [
  ['overview', 'Обзор', LayoutDashboard],
  ['inference', 'Инференс', MessageSquareText],
  ['runs', 'Эксперименты', FlaskConical],
  ['compare', 'Сравнение', Columns2],
  ['caa', 'Настройка CAA', SlidersHorizontal],
] as const
const repo = 'https://github.com/imurbestfriend/year-project-158'
const path = () => {
  const id = location.hash === '#play' ? 'inference' : location.hash.slice(1)
  return links.find(([key]) => key === id) ?? links[0]
}
const navigate = (s: string) => {
  location.hash = s
}
function App() {
  const [[page, title], setPage] = useState(path)
  const { runs, curves, selected, setSelected, curveError, error, busy, date, refresh } =
    useResearch()
  const [dark, setDark] = useState(localStorage.theme === 'dark')
  const [mobile, setMobile] = useState(false),
    [collapsed, setCollapsed] = useState(false)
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
          <span>
            Проект 158<small>НИУ ВШЭ · 2026/27</small>
          </span>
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
          <span className="crumb">Проект 158</span>
          <ChevronRight className="crumb" size={14} />
          <b>{title}</b>
          <div className="spacer" />
          {page !== 'inference' && (
            <>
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
            </>
          )}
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
          {error && page !== 'inference' && (
            <div className="warn">
              API недоступен. {date ? 'Показаны последние загруженные данные.' : ''}{' '}
              <button onClick={refresh}>Повторить</button>
            </div>
          )}
          <div hidden={page !== 'inference'}>
            <Inference />
          </div>
          {page === 'inference' ? null : page === 'caa' ? (
            <CaaSettings runs={runs} />
          ) : !runs.length ? (
            busy ? (
              <div className="empty">Загружаем эксперименты…</div>
            ) : (
              !error && <div className="empty">В базе пока нет экспериментов.</div>
            )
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
          ) : (
            <Catalog {...{ runs, mode: page, selected, setSelected, navigate }} />
          )}
        </main>
      </div>
    </div>
  )
}
createRoot(document.getElementById('root')!).render(<App />)

import { useEffect, useRef } from 'react'
import { ExternalLink, X } from 'lucide-react'
import type { Run } from '../api/lab'
import { pct, name, color } from '../lib/research'
import { metrics, splits } from '../lib/catalog'
import { Button } from './ui/button'
export function Method({ run }: { run: Run }) {
  return (
    <span className="cat-method">
      <i style={{ background: color(run.method) }} />
      {name(run.method)}
    </span>
  )
}

export function Detail({ run, close }: { run: Run; close: () => void }) {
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
          {splits[run.split]} · {{ cp3: 'CP3', demo: 'Снимок', mlflow: 'MLflow' }[run.source]} · {run.id}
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

import type { ReactNode } from 'react'
import { Info } from 'lucide-react'
import { methods, color, name } from '../lib/research'
export function Panel({
  title,
  hint,
  action,
  children,
  note,
}: {
  title: string
  hint: string
  action?: ReactNode
  children: ReactNode
  note?: string
}) {
  return (
    <section className="plotpanel">
      <div className="panelhead">
        <div>
          <h2>{title}</h2>
          <p>{hint}</p>
        </div>
        {action}
      </div>
      {children}
      {note && (
        <div className="note">
          <Info size={14} />
          {note}
        </div>
      )}
    </section>
  )
}
export function Tabs({
  labels,
  index,
  change,
}: {
  labels: string[]
  index: number
  change: (i: number) => void
}) {
  return (
    <div className="switch">
      {labels.map((label, i) => (
        <button key={label} aria-pressed={index === i} onClick={() => change(i)}>
          {label}
        </button>
      ))}
    </div>
  )
}
export function Legend({ items = methods }: { items?: string[] }) {
  return (
    <div className="leg">
      {items.map((m) => (
        <span key={m}>
          <i style={{ background: color(m) }} />
          {name(m)}
        </span>
      ))}
    </div>
  )
}

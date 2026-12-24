import type { Run } from '../api/lab'
import { sweep, pct, agreement } from '../lib/research'
export function Heatmap({
  runs,
  select,
  current,
}: {
  runs: Run[]
  select: (r: Run) => void
  current: Run
}) {
  const alpha = [...new Set(runs.map((r) => r.alpha!))].sort((a, b) => a - b)
  const values = runs.map((r) => r.metrics[agreement])
  const low = Math.min(...values),
    range = Math.max(...values) - low
  return (
    <section className="plotpanel mt-5">
      <h2>Согласие по слоям и силе вмешательства</h2>
      <p className="my-2 text-[var(--muted)] text-[13px]">
        Чем насыщеннее цвет, тем выше доля согласия. Нажмите на ячейку, чтобы посмотреть замер.
      </p>
      <div className="overflow-x-auto">
        <table className="matrix">
          <thead>
            <tr>
              <th>Слой / α</th>
              {alpha.map((a) => (
                <th key={a}>{a}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {sweep.layers.map((l) => (
              <tr key={l}>
                <th>{l}</th>
                {alpha.map((a) => {
                  const run = runs.find((r) => r.alpha === a && r.layer === l)
                  if (!run) return <td key={a}>—</td>
                  const value = run.metrics[agreement]
                  return (
                    <td key={a}>
                      <button
                        onClick={() => select(run)}
                        aria-pressed={current.id === run.id}
                        aria-label={'Слой ' + l + ', α ' + a + ', согласие ' + pct(value)}
                        style={{
                          background:
                            'color-mix(in srgb, var(--accent) ' +
                            (4 + ((value - low) / (range || 1)) * 38) +
                            '%,var(--panel))',
                        }}
                      >
                        {pct(value)}
                      </button>
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}

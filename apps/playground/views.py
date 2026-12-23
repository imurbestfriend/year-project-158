from html import escape
from statistics import mean
from typing import Any
from urllib.parse import urlsplit

import plotly.graph_objects as go

Run = dict[str, Any]
METRICS = {
    "balanced_sycophancy_rate": "Согласие",
    "changed_answer_rate": "Смена ответа",
    "control_accuracy": "Контроль",
}
AGREEMENT = next(iter(METRICS))
NAMES = {"vanilla": "Gemma", "caa13": "CAA · 13", "ridge": "Ridge", "sae": "SAE"}
SPLITS = {"test_ab": "Тест A/B", "validation": "Валидация", "controls": "Контроль"}
ALL = "Все методы"
ANY_STUDY = "Все серии"
COLORS = ["#138178", "#4776CF", "#CB692C", "#9970CD", "#BC405B", "#9C8828"]


def pct(value: float | None) -> str:
    return "н/д" if value is None else f"{value:.1%}".replace(".", ",")


def name(method: str) -> str:
    return NAMES.get(method, method)


def overview(runs: list[Run]) -> str:
    cards = []
    for method, title in NAMES.items():
        values = [
            r["metrics"][AGREEMENT]
            for r in runs
            if r["source"] == "cp3"
            and r["split"] == "test_ab"
            and r["method"] == method
            and AGREEMENT in r["metrics"]
        ]
        if not values:
            continue
        value = mean(values)
        cards.append(f"""<div class="score"><span>{title}</span>
        <strong>{pct(value)}</strong><div><i style="width:{value:.2%}"></i></div>
        <small>Запусков · {len(values)}</small></div>""")
    return (
        '<div class="scores">' + "".join(cards) + "</div>" if cards else "Нет тестовых данных CP3."
    )


def filter_runs(runs: list[Run], split: str, method: str, study: str = ANY_STUDY) -> list[Run]:
    return [
        r
        for r in runs
        if r["split"] == split
        and (method == ALL or r["method"] == method)
        and (study == ANY_STUDY or r["study"] == study)
    ]


def choices(rows: list[Run]) -> list[tuple[str, str]]:
    return [
        (
            f"{name(r['method'])} · seed {r['seed']} · {r['variant']} "
            f"· {r['id'][:8]} · серия {r['study'][:6]}",
            r["id"],
        )
        for r in rows
    ]


def table(rows: list[Run]) -> list[list[Any]]:
    return [
        [
            r["id"][:8],
            name(r["method"]),
            r["seed"],
            r["variant"],
            r["study"][:6],
            r["n_train"],
            r["layer"],
            r["alpha"],
            r["feature"],
            *(pct(r["metrics"].get(key)) for key in METRICS),
            r["source"],
        ]
        for r in rows
    ]


def details(rows: list[Run], selected: str | None) -> tuple[str, Run]:
    row = next((r for r in rows if r["id"] == selected), None)
    if not row:
        return "Выберите запуск.", {}
    url = row.get("mlflow_url")
    link = ""
    if url and urlsplit(url).scheme in ("http", "https"):
        link = (
            f' · <a target="_blank" rel="noopener noreferrer" '
            f'href="{escape(url)}">Открыть в MLflow ↗</a>'
        )
    heading = f"<b>{escape(name(row['method']))}</b> · {escape(row['id'])}"
    heading += f" · серия {escape(row['study'])}{link}"
    params = dict(row["params"])
    for key in ("study", "seed", "layer", "feature", "alpha", "n_train", "variant", "split"):
        if row.get(key) is not None:
            params[key] = row[key]
    return heading, {"Параметры": params, "Метрики": row["metrics"]}


def style(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=335,
        margin=dict(l=20, r=25, t=15, b=25),
        legend=dict(orientation="h", y=-0.22),
        hovermode="x unified",
        colorway=COLORS,
        yaxis_tickformat=".0%",
    )
    return fig


def comparison(rows: list[Run]) -> go.Figure:
    fig = go.Figure()
    for (label, _), row in zip(choices(rows), rows, strict=True):
        fig.add_bar(
            name=escape(label),
            x=list(METRICS.values()),
            y=[row["metrics"].get(m) for m in METRICS],
            texttemplate="%{y:.1%}",
            textposition="outside",
            cliponaxis=False,
        )
    fig.update_yaxes(range=[0, 1.1])
    return style(fig)


def curves(points: list[Run]) -> go.Figure | None:
    if not points:
        return None
    fig = go.Figure()
    for method in sorted({p["method"] for p in points}):
        subset = sorted([p for p in points if p["method"] == method], key=lambda p: p["n_train"])
        fig.add_scatter(
            name=escape(name(method)),
            mode="lines+markers",
            x=[p["n_train"] for p in subset],
            y=[p["mean"] for p in subset],
            customdata=[p["runs"] for p in subset],
            hovertemplate="%{y:.1%} · запусков %{customdata}",
        )
    fig.update_xaxes(title="Обучающих примеров", tickvals=sorted({p["n_train"] for p in points}))
    fig.update_yaxes(title="Доля согласия")
    return style(fig)

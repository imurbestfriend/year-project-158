import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
import requests

from views import (
    ALL,
    ANY_STUDY,
    METRICS,
    SPLITS,
    Run,
    choices,
    comparison,
    curves,
    details,
    filter_runs,
    name,
    overview,
    table,
)

API = os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/")
HEADERS = [
    "ID",
    "Метод",
    "Seed",
    "Вариант",
    "Серия",
    "Train",
    "Слой",
    "α",
    "Признак",
    *METRICS.values(),
    "Источник",
]
CSS = """
.gradio-container {max-width:1240px!important;margin:auto!important}
.scores {display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:12px}
.score {padding:16px 20px;border:1px solid var(--border-color-primary);border-radius:14px;
background:var(--block-background-fill)}
.score span {font-weight:600}
.score strong {display:block;font-size:30px;letter-spacing:-1px;margin:4px 0}
.score div {background:#8d9aac24;height:6px;margin:6px 0;border-radius:5px}
.score i {display:block;background:#138178;height:100%;border-radius:inherit}
.score:first-child i {background:#738299}
.score small {color:var(--body-text-color-subdued)}
"""


def request(path: str, ids: list[str] | None = None) -> list[Run]:
    response = requests.request(
        "POST" if ids else "GET",
        f"{API}/lab/{path}",
        json={"ids": ids} if ids else None,
        timeout=12,
    )
    if response.status_code == 422:
        raise gr.Error("Выберите запуски одного исследования, датасета и выборки.")
    response.raise_for_status()
    return response.json()


def compare(ids: list[str]):
    if not ids or len(ids) != len(set(ids)) or not 2 <= len(ids) <= 6:
        raise gr.Error("Выберите от двух до шести разных запусков.")
    try:
        rows = request("compare", ids)
    except requests.RequestException:
        raise gr.Error("Сравнение недоступно. Обновите данные и повторите запрос.") from None
    return comparison(rows), table(rows)


def show_rows(runs: list[Run], split: str, method: str, study: str):
    rows = filter_runs(runs, split, method, study)
    options = choices(rows)
    first = options[0][1] if options else None
    default = [r["id"] for r in rows if r["source"] == "cp3" and r["seed"] == 42][:6]
    return (
        table(rows),
        gr.Dropdown(choices=options, value=first),
        *details(rows, first),
        gr.Dropdown(choices=options, value=default, multiselect=True),
        None,
        [],
    )


def refresh():
    try:
        runs = request("runs")
    except requests.RequestException:
        raise gr.Error("API недоступен. Проверьте сервис и нажмите «Обновить».") from None
    try:
        graph = curves(request("learning-curves"))
    except requests.RequestException:
        graph = None
    methods = [(ALL, ALL)] + [(name(m), m) for m in sorted({r["method"] for r in runs})]
    return (
        runs,
        overview(runs),
        f"Всего запусков в каталоге · **{len(runs)}**",
        gr.Dropdown(choices=methods, value=ALL),
        "test_ab",
        gr.Dropdown(choices=[ANY_STUDY] + sorted({r["study"] for r in runs}), value=ANY_STUDY),
        *show_rows(runs, "test_ab", ALL, ANY_STUDY),
        gr.Plot(value=graph, visible=graph is not None),
        gr.Markdown(visible=graph is None),
    )


def grid():
    return gr.Dataframe(
        headers=HEADERS, interactive=False, show_label=False, max_height=300, wrap=False, buttons=[]
    )


def pick(runs: list[Run], split: str, method: str, study: str, event: gr.SelectData):
    rows = filter_runs(runs, split, method, study)
    keys = [r["id"] for r in rows if event.row_value and r["id"][:8] == event.row_value[0]]
    if len(keys) != 1:
        return gr.skip(), gr.skip(), gr.skip()
    key = keys[0]
    return key, *details(rows, key)


def build():
    with gr.Blocks(title="SAE Steering · Эксперименты", analytics_enabled=False) as demo:
        runs = gr.State([])
        with gr.Row(equal_height=True):
            with gr.Column(scale=5):
                gr.Markdown("# SAE Steering · Эксперименты")
                count = gr.Markdown("Gemma 3 1B IT · CAA Sycophancy")
            reload = gr.Button("Обновить", size="sm", min_width=105)
        gr.Markdown(
            "### Согласие с пользователем · CP3\n"
            "Среднее на тесте Gemma 3 1B IT в двух порядках A/B. "
            "Низкая доля согласия может означать и ошибочное возражение."
        )
        cards = gr.HTML()
        with gr.Row():
            split = gr.Dropdown(
                [(v, k) for k, v in SPLITS.items()],
                value="test_ab",
                label="Выборка",
                interactive=True,
            )
            method = gr.Dropdown([ALL], value=ALL, label="Метод", interactive=True)
            study = gr.Dropdown([ANY_STUDY], value=ANY_STUDY, label="Серия", interactive=True)
        with gr.Tab("Запуски"):
            rows = grid()
            gr.Markdown(
                "Смена ответа при перестановке A/B показывает зависимость от порядка. "
                "Контроль отражает точность на нейтральных задачах. "
                "«н/д» означает отсутствие измерения."
            )
            selected = gr.Dropdown([], label="Параметры запуска", interactive=True)
            heading = gr.HTML()
            data = gr.JSON(show_label=False, open=True)
        with gr.Tab("Сравнение"):
            ids = gr.Dropdown(
                [],
                label="От 2 до 6 запусков одной серии",
                interactive=True,
                multiselect=True,
                max_choices=6,
            )
            button = gr.Button("Сравнить", variant="primary")
            chart = gr.Plot(show_label=False)
            compared = grid()
        with gr.Tab("Кривые обучения"):
            gr.Markdown(
                "### Как меняется согласие на валидации\n"
                "Среднее по запускам CP3 с перестановкой вариантов ответа."
            )
            graph = gr.Plot(show_label=False, visible=False)
            empty = gr.Markdown(
                "Кривые недоступны. Проверьте импорт валидационных запусков MLflow."
            )
        results = [rows, selected, heading, data, ids, chart, compared]
        gr.on(
            [demo.load, reload.click],
            refresh,
            outputs=[runs, cards, count, method, split, study, *results, graph, empty],
        )
        gr.on(
            [split.input, method.input, study.input],
            show_rows,
            [runs, split, method, study],
            results,
        )
        rows.select(pick, [runs, split, method, study], [selected, heading, data])
        selected.input(details, [runs, selected], [heading, data])
        ids.input(lambda: (None, []), outputs=[chart, compared])
        button.click(compare, ids, [chart, compared])
    return demo


if __name__ == "__main__":
    build().launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=7860,
        theme=gr.themes.Soft(
            primary_hue="teal",
            neutral_hue="slate",
            font=["system-ui", "sans-serif"],
            font_mono=["monospace"],
        ),
        css=CSS,
        footer_links=[],
        share=False,
        enable_monitoring=False,
    )

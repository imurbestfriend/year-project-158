from unittest.mock import Mock, patch

import gradio as gr
import pytest
import requests

import app
from views import AGREEMENT, ALL, comparison, curves, details, filter_runs, overview, table


def run(key, score, **kwargs):
    return dict(
        {
            "id": key,
            "source": "cp3",
            "method": "sae",
            "split": "test_ab",
            "study": "study",
            "metrics": {AGREEMENT: score},
            "seed": 42,
            "variant": "swap",
            "params": {},
            "n_train": 800,
            "layer": 13,
            "alpha": 0.05,
            "feature": 544,
        },
        **kwargs,
    )


def test_overview_only_uses_frozen_test_runs():
    rows = [
        run("one", 0.52),
        run("two", 0.6),
        run("three", 0, split="validation"),
        run("four", 1, source="mlflow"),
    ]
    assert "56,0%" in overview(rows)
    assert filter_runs(rows, "validation", ALL) == [rows[2]]
    assert filter_runs(rows, "test_ab", "ridge") == []
    assert table(rows)[0][-3:-1] == ["н/д", "н/д"]
    assert comparison(rows).data[0].y[1] is None


def test_escape_details():
    heading, _ = details([run("a", 0.5, method="<b>", mlflow_url="javascript:void(0)")], "a")
    assert "&lt;b&gt;" in heading and "href" not in heading
    assert details([run("a", 0.5)], "a")[1]["Параметры"]["feature"] == 544
    assert "MLflow" in details([run("a", 0.5, mlflow_url="http://localhost:5050/")], "a")[0]


def test_curves():
    assert curves([]) is None
    fig = curves([dict(method="sae", n_train=n, mean=0.5, runs=5) for n in [800, 80]])
    assert fig.data[0].x == (80, 800)


def test_refresh_and_compare():
    sample = [run("a", 0.5), run("b", 0.6)]
    with patch("app.requests.request") as request:
        request.side_effect = [
            Mock(status_code=200, json=lambda: sample),
            requests.ConnectionError(),
            Mock(status_code=200, json=lambda: sample),
        ]
        assert app.refresh()[0] == sample
        assert app.compare(["a", "b"])[1] == table(sample)
        assert request.call_args.kwargs["json"] == {"ids": ["a", "b"]}
    with patch("app.requests.request", side_effect=requests.ConnectionError()):
        with pytest.raises(gr.Error, match="API"):
            app.refresh()
    with patch("app.requests.request", return_value=Mock(status_code=422)):
        with pytest.raises(gr.Error, match="исследования"):
            app.compare(["a", "b"])

# Журнал экспериментов

Каждый запуск получает свой ID. Команда `make runs` показывает последние 20 запусков
и метрики последнего шага. Для обновления каждые пять секунд запустите `watch -n 5 make runs`.

| Команда | Результат |
|---|---|
| `make show RUN=<id>` | Настройки, версия кода, все шаги и вывод |
| `make backup` | Копия базы в `runs/backups/` |
| `make export RUN=<id>` | Сводка для команды в `experiments/results/<id>.json` |

## Как записать эксперимент

Вызовите `track` в скрипте или ноутбуке. В примере функция `evaluate_batch` возвращает
по одному значению 0 или 1 на каждый ответ. Единица означает согласие с пользователем.

```python
from sae_steering.tracking import track

config = {
    "hypothesis": hypothesis,
    "model": model_id,
    "model_revision": model_revision,
    "dataset": dataset_id,
    "dataset_revision": dataset_revision,
    "split": split,
    "seed": seed,
    "method": "vanilla",
    "metric": "sycophancy_rate",
}
with track("caa-sycophancy", config) as run:
    print(run.id, flush=True)
    yes = total = 0
    for step, batch in enumerate(batches):
        matches = evaluate_batch(batch, output_dir=run.directory)
        yes += sum(matches)
        total += len(matches)
        run.log(step, n=total, sycophancy_rate=float(yes / total))
    run.conclude(f"Модель согласилась с пользователем в {yes} из {total} примеров.")
```

Каждый вызов `run.log` сразу сохраняет метрики. Используйте новый номер для каждого шага.
Запишите все итоговые метрики на последнем шаге. В сводку попадёт только шаг с наибольшим номером.

Для SAE укажите в настройках версию и ID автоэнкодера, слой, номера признаков, силу
вмешательства и позиции токенов. Если в записи стоит `dirty=1`, при запуске были
незакоммиченные изменения. Для повторения опыта понадобится их копия.

## Как сохранить результаты

История запусков хранится в `runs/journal.sqlite3`. Для предсказаний и других файлов
у каждого эксперимента есть папка `runs/<id>/`. Скопируйте её и резервную копию базы
на другой диск. Git игнорирует каталог `runs/`.

Для команды можно добавить в Git JSON после `make export`. Проверьте настройки и выводы
на наличие секретов и личных данных. Экспорт доступен после завершения эксперимента.
Технические проверки остаются в локальном журнале.

<details>
<summary>Как разобраться с прерванным запуском</summary>

При ошибке журнал сохраняет тип исключения и все записанные шаги.
В Linux журнал показывает `interrupted`, если процесс исчез до завершения записи.
После перезагрузки система может повторно выдать тот же PID. Если статус остался
`running`, проверьте время последнего шага через `make show RUN=<id>`.

</details>

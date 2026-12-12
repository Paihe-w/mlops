# Семинар 4. Мониторинг и CI

```bash
python service/app.py -m baseline_const
curl -X POST http://127.0.0.1:5500/api/numbers \
  -H 'Authorization: Bearer change_me' -H 'Content-Type: application/json' \
  -d '{"area":54.5,"rooms":2,"floor":5,"total_floors":12}'
```

Откройте `http://127.0.0.1:5500/dashboard`. В таблице видны входные параметры, признаки
модели, ответ, HTTP-код и время обработки каждого запроса с действующим токеном.
Карточки показывают общее число записей, число успешных предсказаний, среднюю цену,
p95 и долю ответов 5xx. Последние две метрики считаются по последним 100 записям,
для которых есть соответствующие измерения. Старые логи остаются доступны после
обновления схемы SQLite.

В GitHub Actions workflow `ML Service CI` запускает Ruff и Pytest для PR и при push
в `main`. Его можно запустить вручную через вкладку Actions.

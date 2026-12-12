# Семинар 5. RAG-подбор квартир

Подготовьте XLSX из учебной папки `data/`. В выгрузке должны быть ссылки на объявления
и тексты описаний. После установки Ollama запустите в отдельном терминале `ollama serve`.
В терминале с активным окружением Python выполните:

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:3b
python extract_descriptions.py
python service/app.py -m baseline_const
```

Команда `extract_descriptions.py` извлекает описания в `features/listings.db`, вычисляет
эмбеддинги через Ollama и сохраняет векторную базу Chroma в `features/chroma/`.
При обновлении Excel-файлов повторите команду. После завершения индексации сервис
переключится на свежую версию при следующем запросе.

На странице `http://127.0.0.1:5500` введите токен из `.env` или `.env.example` и запрос,
например «Двухкомнатная квартира с ремонтом рядом с парком». Можно вызвать API напрямую:

```bash
curl -X POST http://127.0.0.1:5500/api/chat \
  -H 'Authorization: Bearer change_me' -H 'Content-Type: application/json' \
  -d '{"question":"Квартира с ремонтом рядом с парком"}'
```

Haystack передаёт эмбеддинг запроса в Chroma, выбирает до `RAG_TOP_K` документов
и передаёт их в контекст модели. Ответ API содержит текст и карточки исходных объявлений.
Номера в ответе соответствуют порядку карточек. Результаты сортируются по близости текста.

Параметры `OLLAMA_URL`, `OLLAMA_EMBED_MODEL`, `OLLAMA_LLM_MODEL`, `LISTINGS_DB_PATH`,
`RAG_INDEX_PATH` и `RAG_TOP_K` задаются в окружении или `.env`.
При смене модели эмбеддингов пересоберите векторную базу.

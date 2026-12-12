# Курс MLOps
Это учебный проект, направленный на создание модели машинного обучения для прогнозирования цен на жилье. 
Папка с [лекциями курса](https://drive.google.com/drive/folders/1HsI7IYoc-BrBrA6SRhxm1tzyCLtwnKht?usp=sharing).  
Модель использует различные характеристики объектов недвижимости для предсказания их рыночной стоимости.

## Защита семинаров

Отчет по семинарам сдается в личной беседе.  
Сделайте форк репозитория или заведите свой. 
Под каждую тему заводите отдельную ветку, merge в main через pull request. 
Ветки после PR не удалять! 
После прохождения курса ваш репо помимо main должен содержать следующие dev ветки: 
1. Разработка дизайн документа
2. Внедрение DVC
3. Внедрение MLflow
4. Внедрение дашборда мониторинга, CI/CD github actions
5. Внедрение чата Haystack + Ollama


### Архитектура сервиса 
![](img/arch.png)


### Как запустить
1. Клонируйте репозиторий:
```bash
git clone https://github.com/Paihe-w/mlops.git
cd mlops
```

2. Создайте venv и установите зависимости:
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

3. Запустите сервис с базовой моделью:
```sh
python service/app.py -m baseline_const
```
Веб-интерфейс доступен на `http://127.0.0.1:5500`, API — на `POST /api/numbers`.
После обучения можно выбрать `mlflow_champion` через параметр `-m` или переменную `MODEL_NAME`.

Чтобы добавить новую модель, объявите функцию `def my_model(X): ...` в `service/predict.py`
и зарегистрируйте её в словаре `MODELS` — после этого её можно выбрать через `-m` / `MODEL_NAME`.

## Сбор данных
Для сбора данных используем [Instant data scraper](https://chromewebstore.google.com/detail/instant-data-scraper/ofaokhiedipichpaobibbnahnkdoiiah?pli=1)


### Версионирование данных и подготовка признаков (DVC)

Команды для macOS/Linux выполняются из корня репозитория в активном окружении Python.
Для семинара 2 достаточно установить `python -m pip install dvc pandas openpyxl`.

DVC уже инициализирован в репозитории. В истории есть коммит с `dvc init` и каталог `.dvc/`.
`data.dvc` хранит хеш исходной выгрузки курса. Сами рабочие Excel-файлы находятся в DVC-хранилище.
В форке по умолчанию настроена папка `mlops-dvc-storage` рядом с каталогом репозитория.
Новое локальное хранилище пустое. Если доступно общее хранилище с исходной версией данных,
укажите его как локальную настройку и восстановите данные:

```bash
dvc remote add --local --default course /path/to/course-dvc-storage
dvc pull data.dvc
dvc repro prepare
dvc status
```

Этап `prepare` читает `data/` и создаёт `features/raw_features.csv` и
`features/train_features.csv`. Для новой выгрузки поместите Excel-файлы в `data/`, запустите
`dvc add data`, `dvc repro prepare` и `dvc push`. Зафиксируйте `data.dvc` и `dvc.lock`
в Git. `dvc remote list` показывает, куда отправятся файлы.

#### Проверка на демонстрационной выгрузке

В книге `tests/fixtures/listings_demo.xlsx` пять вымышленных строк, включая повтор объявления
и запись без цены. В отдельном клоне можно сохранить эту версию в DVC, восстановить её из
хранилища и проверить подготовку данных:

```bash
demo_dir=$(mktemp -d)
git clone . "$demo_dir/mlops"
cd "$demo_dir/mlops"
mkdir -p data
cp tests/fixtures/listings_demo.xlsx data/
dvc add data
dvc repro prepare
dvc push data.dvc

git add data.dvc dvc.lock
git -c user.name="DVC Demo" -c user.email="dvc-demo@example.invalid" commit -m "Track demo data locally"
git clone . "$demo_dir/restore"
cd "$demo_dir/restore"
dvc pull data.dvc
dvc repro prepare
dvc status
```

Для проверки двух версий в тесте `tests/test_dvc_pipeline.py` меняется цена первого
объявления с 5,2 до 6,2 млн ₽. Обе версии отправляются командой `dvc push`, затем
в двух свежих клонах команда `dvc pull` восстанавливает XLSX для нужного коммита.
Проверить сценарий можно командой `python -m pytest -v tests/test_dvc_pipeline.py`.

Результат — четыре уникальных объявления в `raw_features.csv` и три строки с ценой
в `train_features.csv`. Демонстрационная книга предназначена для проверки конвейера.

### Признаки
Используемые данные включают следующие характеристики:
* Площадь жилья
* Количество комнат
* Этаж квартиры
* Этажей в доме

### RAG-чат по описаниям объявлений

Haystack ищет похожие квартиры в Chroma и передаёт их описания локальной модели Ollama.
[Запуск и настройка RAG-чата](docs/rag.md).

## Содержание курса

### Тема 1. Введение в MLOps
* Введение в MLOps
* Бизнес анализ
* Дизайн документ

### Тема 2 Data Ops
* Форматы и модели данных
* Настройка конвеера сбора данных
* Отбор и разметка данных. Несбалансированные выборки
* Аугментация данных
* Предварительная обработка  признаков

### Тема 3 Model Ops

[Практика по MLflow](docs/mlflow.md)

* Разделение выборки и утечка данных
* Постановка задачи ML
* Виды моделей ML и рекомендации по выбору
* Выбор функции потерь
* Ансамбли моделей
* Разработка, трекинг и логирование
* Mlflow: сценарии, архитектура, альтернативы
* Auto ML
* Распределенное обучение
* Офлайн оценка
* Оценка подмножеств (срезов) данных

### Тема 4 Dev Ops

[Практика по мониторингу и CI](docs/monitoring.md)
* Разработка моделей предиктивной аналитики и оценка метрик
* Внедрение моделей в бизнес
* Инфраструктура инференса моделей


### Тема 5 LLM Ops

* Модель, промпты и данные
* RAG и оценка качества
* Развертывание и мониторинг

## Лицензирование
Этот проект распространяется под лицензией MIT. 
Смотрите файл LICENSE для деталей.

## Контакты
Для вопросов и предложений обращайтесь:
* Email: ailabintsev@fa.ru

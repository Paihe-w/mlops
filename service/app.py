import argparse
from datetime import datetime
import json
from math import ceil, isfinite
import os
import sqlite3
from logging.config import dictConfig
from time import perf_counter

from flask import Flask, render_template, request

dictConfig(
    {
        "version": 1,
        "formatters": {
            "default": {
                "format": "[%(asctime)s] %(levelname)s in %(module)s: %(message)s",
            }
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "stream": "ext://sys.stdout",
                "formatter": "default",
            },
            "file": {
                "class": "logging.FileHandler",
                "filename": "service/flask.log",
                "encoding": "utf-8",
                "formatter": "default",
            },
        },
        "root": {"level": "DEBUG", "handlers": ["console", "file"]},
    }
)

app = Flask(__name__)

import dotenv
config = {
    **dotenv.dotenv_values('.env.example'),
    **{k: v for k, v in dotenv.dotenv_values('.env').items() if v is not None},
    **os.environ,
}

from flask_cors import CORS
cors = CORS(app, resources={r"/api/*": {"origins": config.get("ORIGIN", "http://localhost:5500")}})

from flask_httpauth import HTTPTokenAuth
auth = HTTPTokenAuth(scheme='Bearer')
tokens = {config['APP_TOKEN']: "user1"}


@auth.verify_token
def verify_token(token):
    if token in tokens:
        return tokens[token]


try:
    from . import predict as prediction_models
except ImportError:
    import predict as prediction_models

# RAG-чат не должен ломать сервис, если haystack/ollama не установлены
try:
    try:
        from . import llm_chat
    except ImportError:
        import llm_chat
    LLM_IMPORT_ERROR = None
except ImportError as exc:
    llm_chat = None
    LLM_IMPORT_ERROR = str(exc)

# Значения из .env(.example) доступны llm_chat через переменные окружения
for _key in ("OLLAMA_URL", "OLLAMA_EMBED_MODEL", "OLLAMA_LLM_MODEL", "LISTINGS_DB_PATH",
             "RAG_INDEX_PATH", "RAG_TOP_K"):
    if config.get(_key):
        os.environ[_key] = config[_key]

MODEL_NAME = config.get("MODEL_NAME", "baseline_const")
DB_PATH = config.get("PREDICTIONS_DB_PATH", "service/predictions.db")

app.config["model_name"] = MODEL_NAME
app.config["predictor"] = None


# ----------------------------- Работа с SQLite -----------------------------
def get_db_connection() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Создает таблицу логов предсказаний в SQLite, если её еще нет."""
    with get_db_connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                model TEXT NOT NULL,
                status TEXT NOT NULL,
                raw_input TEXT NOT NULL,
                features TEXT,
                prediction INTEGER,
                error TEXT,
                http_status INTEGER,
                latency_ms REAL
            )
            """
        )
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(prediction_logs)")}
        for name, kind in (("http_status", "INTEGER"), ("latency_ms", "REAL")):
            if name not in columns:
                conn.execute(f"ALTER TABLE prediction_logs ADD COLUMN {name} {kind}")


def log_prediction(
    raw_input: dict,
    features: dict | None,
    output_price: int | None,
    http_status: int,
    latency_ms: float,
    error: str | None = None,
):
    """Записывает вход и выход модели в SQLite."""
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO prediction_logs
                (timestamp, model, status, raw_input, features, prediction, error, http_status, latency_ms)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                app.config.get("model_name", MODEL_NAME),
                "success" if http_status == 200 else "error",
                json.dumps(raw_input, ensure_ascii=False),
                json.dumps(features, ensure_ascii=False) if features else None,
                output_price,
                error,
                http_status,
                latency_ms,
            ),
        )
        conn.commit()


def get_dashboard_data(limit: int = 100) -> tuple[list[dict], dict]:
    """Возвращает последние записи и агрегированную статистику из SQLite."""
    with get_db_connection() as conn:
        stats_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END) AS ok_count,
                AVG(CASE WHEN status = 'success' THEN prediction END) AS avg_price
            FROM prediction_logs
            """
        ).fetchone()

        rows = conn.execute(
            """
            SELECT id, timestamp, model, status, raw_input, features, prediction, error,
                   http_status, latency_ms
            FROM prediction_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    records = []
    for r in rows:
        records.append({
            "id": r["id"],
            "timestamp": r["timestamp"],
            "model": r["model"],
            "status": r["status"],
            "raw_input": json.loads(r["raw_input"]) if r["raw_input"] else {},
            "features": json.loads(r["features"]) if r["features"] else None,
            "prediction": r["prediction"],
            "error": r["error"],
            "http_status": r["http_status"],
            "latency_ms": r["latency_ms"],
        })

    latencies = sorted(row["latency_ms"] for row in rows if row["latency_ms"] is not None)
    http_codes = [row["http_status"] for row in rows if row["http_status"] is not None]
    error_count = sum(code >= 500 for code in http_codes)
    stats = {
        "latency_p95_ms": latencies[ceil(0.95 * len(latencies)) - 1] if latencies else None,
        "error_5xx_pct": 100 * error_count / len(http_codes) if http_codes else None,
        "measured_count": len(http_codes),
        "total": stats_row["total"] or 0,
        "ok_count": stats_row["ok_count"] or 0,
        "avg_price": stats_row["avg_price"] or 0,
    }
    return records, stats


init_db()


# ----------------------------- Маршруты API -----------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/numbers", methods=["POST"])
@auth.login_required
def process_numbers():
    started = perf_counter()
    payload = request.get_json(silent=True)
    data = payload if isinstance(payload, dict) else {}
    features = None
    price = None
    error = None
    http_status = 200

    try:
        area = float(data["area"])
        rooms = int(data["rooms"])
        floor = int(data["floor"])
        total_floors = int(data["total_floors"])
        if not isfinite(area) or area <= 0 or rooms < 0 or not 1 <= floor <= total_floors:
            raise ValueError("Недопустимые параметры квартиры")
        features = {
            "total_meters": area,
            "floors_count": total_floors,
            "rooms_1": rooms == 1,
            "rooms_2": rooms == 2,
            "rooms_3": rooms >= 3,
            "first_floor": floor == 1,
            "last_floor": floor == total_floors,
        }
    except (ValueError, KeyError, TypeError, OverflowError):
        http_status = 400
        error = "Проверьте площадь, число комнат, этаж и этажность."
    else:
        try:
            if app.config["predictor"] is None:
                app.config["predictor"] = prediction_models.get_predictor(app.config["model_name"])
            row = [features[name] for name in prediction_models.FEATURES]
            price = int(app.config["predictor"]([row])[0])
        except NotImplementedError as exc:
            http_status = 501
            error = str(exc)
        except Exception:
            app.logger.exception("Ошибка модели оценки квартир")
            http_status = 503
            error = "Модель временно недоступна."

    latency_ms = (perf_counter() - started) * 1000
    log_prediction(data, features, price, http_status, latency_ms, error=error)
    if error is not None:
        return {"status": "error", "data": error}, http_status
    return {"status": "success", "data": price}


@app.route("/api/chat", methods=["POST"])
@auth.login_required
def chat():
    """RAG-чат: подбор квартир по описанию объявлений (Ollama + Haystack)."""
    data = request.get_json(silent=True) or {}
    question = str(data.get("question") or data.get("message") or "").strip()

    if not question:
        return {"status": "error", "data": "Пустой вопрос"}, 400
    question = question.strip()
    if llm_chat is None:
        return {"status": "error", "data": f"RAG-модуль недоступен: {LLM_IMPORT_ERROR}"}, 503

    try:
        result = llm_chat.ask(question)
    except llm_chat.ChatError as exc:
        app.logger.warning(f"Chat error: {exc}")
        return {"status": "error", "data": str(exc)}, 503
    except Exception as exc:
        app.logger.exception("Chat failed")
        return {"status": "error", "data": f"Ошибка чата: {exc}"}, 500

    app.logger.info("RAG вернул объявлений: %d", len(result["documents"]))
    return {"status": "success", "data": result}


@app.route("/dashboard")
def dashboard():
    records, stats = get_dashboard_data(limit=100)
    return render_template(
        "dash.html",
        records=records,
        stats=stats,
        db_path=DB_PATH,
        active_model=app.config.get("model_name", MODEL_NAME),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-m",
        "--model",
        help="Имя модели из service/predict.py или путь к сохранённой .pkl модели",
        default=MODEL_NAME,
    )
    args = parser.parse_args()

    app.config["model_name"] = args.model
    app.config["predictor"] = prediction_models.get_predictor(args.model)
    app.logger.info(f"Use model: {args.model}")
    app.run(debug=True, port=5500)

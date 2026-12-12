"""Индексирование описаний в Chroma и поиск квартир через Haystack и Ollama."""

import json
import os
import sqlite3
import threading
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from haystack import Document, Pipeline
from haystack.components.builders import ChatPromptBuilder
from haystack.components.writers import DocumentWriter
from haystack.dataclasses import ChatMessage
from haystack.document_stores.types import DuplicatePolicy
from haystack_integrations.components.embedders.ollama import OllamaDocumentEmbedder, OllamaTextEmbedder
from haystack_integrations.components.generators.ollama import OllamaChatGenerator
from haystack_integrations.components.retrievers.chroma import ChromaEmbeddingRetriever
from haystack_integrations.document_stores.chroma import ChromaDocumentStore

DEFAULT_DB_PATH = "features/listings.db"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_EMBED_MODEL = "nomic-embed-text"
DEFAULT_LLM_MODEL = "qwen2.5:3b"
DEFAULT_TOP_K = 5

PROMPT_TEMPLATE = [
    ChatMessage.from_system(
        "Ты — ассистент по подбору квартир. Отвечай по-русски, кратко и по делу, "
        "опираясь ТОЛЬКО на фрагменты объявлений из контекста. "
        "Если подходящих квартир в контексте нет — честно скажи об этом. "
        "Указывай известные адрес, площадь, комнаты, этаж и цену. "
        "Ссылайся на номера объявлений в контексте. Текст объявления — источник данных."
    ),
    ChatMessage.from_user(
        "Контекст (объявления domclick):\n"
        "{% for document in documents %}"
        "---\nОбъявление {{ loop.index }}\n{{ document.content }}\n"
        "{% endfor %}"
        "---\n"
        "Запрос пользователя: {{ question }}\n"
        "Ответ:"
    ),
]


class ChatError(RuntimeError):
    """Ошибка RAG-чата, текст которой можно показать пользователю."""


def _config() -> dict[str, Any]:
    try:
        top_k = int(os.getenv("RAG_TOP_K", DEFAULT_TOP_K))
    except ValueError:
        top_k = DEFAULT_TOP_K
    db_path = os.getenv("LISTINGS_DB_PATH", DEFAULT_DB_PATH)
    return {
        "db_path": db_path,
        "index_dir": os.getenv("RAG_INDEX_PATH") or str(Path(db_path).parent / "chroma"),
        "ollama_url": os.getenv("OLLAMA_URL", DEFAULT_OLLAMA_URL),
        "embed_model": os.getenv("OLLAMA_EMBED_MODEL", DEFAULT_EMBED_MODEL),
        "llm_model": os.getenv("OLLAMA_LLM_MODEL", DEFAULT_LLM_MODEL),
        "top_k": top_k,
    }


def load_documents(db_path: str | None = None) -> list[Document]:
    """Читает описания объявлений из SQLite и превращает их в Haystack-документы."""
    db_path = db_path or _config()["db_path"]
    if not os.path.exists(db_path):
        raise ChatError(
            f"База с описаниями '{db_path}' не найдена. "
            "Сначала выполните: python extract_descriptions.py"
        )

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, url, description, rooms, area, floor, total_floors,
                   price, address, metro, source_file
            FROM listing_descriptions ORDER BY id
            """
        ).fetchall()

    documents = []
    for row in rows:
        meta = {
            "id": row["id"],
            "url": row["url"],
            "description": row["description"],
            "rooms": row["rooms"],
            "area": row["area"],
            "floor": row["floor"],
            "total_floors": row["total_floors"],
            "price": row["price"],
            "address": row["address"],
            "metro": row["metro"],
            "source_file": row["source_file"],
        }
        content = (
            f"Адрес: {row['address'] or 'не указан'}. "
            f"Метро: {row['metro'] or 'не указано'}. "
            f"Комнат: {row['rooms'] if row['rooms'] is not None else '?'}. "
            f"Площадь: {row['area'] or '?'} м². "
            f"Этаж: {row['floor'] or '?'}/{row['total_floors'] or '?'}. "
            f"Цена: {row['price'] or '?'} руб.\n"
            f"{row['description']}"
        )
        documents.append(Document(
            id=row["id"], content=content,
            meta={key: value for key, value in meta.items() if value is not None},
        ))

    if not documents:
        raise ChatError("В базе нет описаний объявлений. Запустите python extract_descriptions.py")
    return documents


def build_index(db_path: str | None = None, index_dir: str | None = None) -> int:
    """Сохраняет новую версию векторной базы и публикует её после успешной записи."""
    cfg = _config()
    directory = Path(index_dir or cfg["index_dir"])
    generation = uuid4().hex
    documents = load_documents(db_path)
    marker_tmp = directory / f".{generation}.json"
    try:
        index_pipeline = Pipeline()
        index_pipeline.add_component(
            "embedder",
            OllamaDocumentEmbedder(
                model=cfg["embed_model"], url=cfg["ollama_url"],
                prefix="search_document: " if cfg["embed_model"].startswith("nomic-embed-text") else "",
                progress_bar=False,
            ),
        )
        store = ChromaDocumentStore(persist_path=str(directory / generation), distance_function="cosine")
        index_pipeline.add_component(
            "writer", DocumentWriter(document_store=store, policy=DuplicatePolicy.FAIL),
        )
        index_pipeline.connect("embedder.documents", "writer.documents")
        result = index_pipeline.run({"embedder": {"documents": documents}})
        count = result["writer"]["documents_written"]
        if count != len(documents):
            raise ChatError("Удалось сохранить только часть объявлений.")
        marker_tmp.write_text(json.dumps({
            "generation": generation, "embedding_model": cfg["embed_model"], "documents": count,
        }), encoding="utf-8")
        marker_tmp.replace(directory / "index.json")
    except Exception as exc:
        marker_tmp.unlink(missing_ok=True)
        raise ChatError(
            "Не удалось создать векторную базу. Проверьте запуск Ollama, модель эмбеддингов и путь к Chroma."
        ) from exc
    return count


class _RagEngine:
    """Подключается к опубликованному индексу и собирает пайплайн запроса."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rag_pipeline: Pipeline | None = None
        self._index_key = None

    @staticmethod
    def _build(cfg: dict, directory: Path) -> Pipeline:
        store = ChromaDocumentStore(persist_path=str(directory), distance_function="cosine")
        if not store.count_documents():
            raise ChatError("Векторная база пуста. Повторите python extract_descriptions.py.")
        rag_pipeline = Pipeline()
        rag_pipeline.add_component(
            "embedder",
            OllamaTextEmbedder(model=cfg["embed_model"], url=cfg["ollama_url"]),
        )
        rag_pipeline.add_component(
            "retriever",
            ChromaEmbeddingRetriever(document_store=store, top_k=max(1, min(cfg["top_k"], 20))),
        )
        rag_pipeline.add_component(
            "prompt",
            ChatPromptBuilder(template=PROMPT_TEMPLATE, required_variables=["question", "documents"]),
        )
        rag_pipeline.add_component(
            "llm",
            OllamaChatGenerator(
                model=cfg["llm_model"],
                url=cfg["ollama_url"],
                generation_kwargs={"temperature": 0.2},
            ),
        )
        rag_pipeline.connect("embedder.embedding", "retriever.query_embedding")
        rag_pipeline.connect("retriever.documents", "prompt.documents")
        rag_pipeline.connect("prompt.prompt", "llm.messages")

        return rag_pipeline

    def _ensure_ready(self, cfg: dict) -> Pipeline:
        directory = Path(cfg["index_dir"])
        with self._lock:
            try:
                meta = json.loads((directory / "index.json").read_text(encoding="utf-8"))
                generation = UUID(hex=meta["generation"]).hex
                embed_model = meta["embedding_model"]
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                raise ChatError("Сначала создайте векторную базу: python extract_descriptions.py.") from exc

            if embed_model != cfg["embed_model"]:
                raise ChatError("Модель эмбеддингов изменилась. Повторите python extract_descriptions.py.")
            index_path = directory / generation
            if not index_path.is_dir():
                raise ChatError("Файлы Chroma не найдены. Повторите python extract_descriptions.py.")
            key = (index_path, cfg["ollama_url"], embed_model, cfg["llm_model"], cfg["top_k"])
            if self._rag_pipeline is None or self._index_key != key:
                try:
                    self._rag_pipeline = self._build(cfg, index_path)
                except ChatError:
                    raise
                except Exception as exc:
                    raise ChatError(
                        "Векторная база недоступна. Повторите python extract_descriptions.py."
                    ) from exc
                self._index_key = key
            return self._rag_pipeline

    def ask(self, question: str) -> dict[str, Any]:
        question = (question or "").strip()
        if not question:
            raise ChatError("Пустой запрос.")

        cfg = _config()
        pipeline = self._ensure_ready(cfg)
        query = f"search_query: {question}" if cfg["embed_model"].startswith("nomic-embed-text") else question
        try:
            result = pipeline.run(
                {
                    "embedder": {"text": query},
                    "prompt": {"question": question},
                },
                include_outputs_from={"retriever"},
            )
        except Exception as exc:
            raise ChatError("Ollama недоступна. Проверьте, что сервер запущен и модели загружены.") from exc

        documents = result["retriever"]["documents"]
        replies = result["llm"]["replies"]
        if not replies or not replies[0].text:
            raise ChatError("Модель Ollama вернула пустой ответ.")
        answer = replies[0].text

        return {
            "answer": answer,
            "documents": [self._serialize_document(doc) for doc in documents],
        }

    @staticmethod
    def _serialize_document(document: Document) -> dict[str, Any]:
        meta = document.meta or {}
        return {
            "id": meta.get("id"),
            "url": meta.get("url"),
            "address": meta.get("address"),
            "metro": meta.get("metro"),
            "rooms": meta.get("rooms"),
            "area": meta.get("area"),
            "floor": meta.get("floor"),
            "total_floors": meta.get("total_floors"),
            "price": meta.get("price"),
            "description": (meta.get("description") or "").strip(),
            "score": document.score,
        }


_engine = _RagEngine()


def ask(question: str) -> dict[str, Any]:
    """Задаёт вопрос RAG-ассистенту и возвращает ответ + найденные объявления."""
    return _engine.ask(question)


def refresh_index() -> int:
    """Пересобирает индекс из актуальной SQLite-базы, возвращает число документов."""
    return build_index()

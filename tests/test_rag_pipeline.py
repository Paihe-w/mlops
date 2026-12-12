import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pandas as pd
import pytest

import extract_descriptions
from service import llm_chat


@pytest.fixture
def ollama_stub(monkeypatch):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, payload))
            if self.path == "/api/embed":
                texts = payload["input"]
                if isinstance(texts, str):
                    texts = [texts]
                embeddings = [[1.0, 0.0] if "тихий двор" in text else [0.0, 1.0] for text in texts]
                result = {"model": payload["model"], "embeddings": embeddings}
            elif self.path == "/api/chat":
                result = {
                    "model": payload["model"],
                    "message": {"role": "assistant", "content": "Подходит объявление 1."},
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 32,
                    "eval_count": 9,
                }
            else:
                self.send_error(404)
                return
            body = json.dumps(result).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        monkeypatch.setenv("OLLAMA_URL", f"http://127.0.0.1:{server.server_port}")
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield requests
        finally:
            server.shutdown()
            thread.join()


def test_extraction_persists_vectors_and_rag_uses_top_k(tmp_path, monkeypatch, ollama_stub):
    data = tmp_path / "data"
    data.mkdir()
    pd.DataFrame([
        ["https://example.invalid/card/sale__flat__101", "Большие окна и тихий двор", "Улица Садовая"],
        ["https://example.invalid/card/sale__flat__102", "Апартаменты у вокзала", "Улица Вокзальная"],
    ], columns=["sNO6x href", "s7NDB", "sS4xs"]).to_excel(data / "ads.xlsx", index=False)

    db = tmp_path / "listings.db"
    monkeypatch.setenv("LISTINGS_DB_PATH", str(db))
    monkeypatch.setenv("RAG_INDEX_PATH", str(tmp_path / "chroma"))
    monkeypatch.setenv("RAG_TOP_K", "1")
    monkeypatch.setenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    monkeypatch.setenv("OLLAMA_LLM_MODEL", "qwen2.5:3b")

    extract_descriptions.main(str(data), str(db))
    index_dir = tmp_path / "chroma"
    manifest = json.loads((index_dir / "index.json").read_text())
    assert manifest["documents"] == 2
    assert (index_dir / manifest["generation"] / "chroma.sqlite3").is_file()
    assert [path for path, _ in ollama_stub] == ["/api/embed"]

    result = llm_chat.ask("Хочу тихий двор")
    assert result["answer"] == "Подходит объявление 1."
    assert [doc["id"] for doc in result["documents"]] == ["101"]
    assert [path for path, _ in ollama_stub] == ["/api/embed", "/api/embed", "/api/chat"]
    prompt = ollama_stub[-1][1]["messages"][-1]["content"]
    assert "Улица Садовая" in prompt
    assert "Улица Вокзальная" not in prompt

"""Command-line entry point and loopback-only web UI."""
import argparse
import json
import mimetypes
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from assistant import models
from assistant.chats import CHAT_ID_RE, ChatStore
from assistant.config import ENV_FILE, PDF_DIR, ROOT
from assistant.index import DATA, Index, ingest_documents, load
from assistant.pipeline import Assistant

MIME = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".pdf": "application/pdf",
    ".png": "image/png",
}


def check_setup():
    """Report local setup without printing secrets or contacting OpenRouter."""
    files = sorted(p for p in PDF_DIR.glob("*.pdf") if p.is_file())
    print(f"PDFs in {PDF_DIR}: {len(files)}")
    for file in files:
        print(" -", file.name)
    print(".env:", "found" if ENV_FILE.is_file() else "absent")
    print("OpenRouter key:", "configured (untested)" if os.getenv("OPENROUTER_API_KEY")
          else "missing - set OPENROUTER_API_KEY in .env for cloud mode")
    try:
        installed = models.versions()
    except models.Unavailable:
        print("Ollama: offline - start the Ollama app")
    else:
        for model, purpose in [(models.A, "search"), (models.B, "optional benchmark")]:
            status = "installed" if model in installed else f"missing - run ollama pull {model}"
            print(f"{model} ({purpose}): {status}")
    try:
        build = (DATA / "current").read_text(encoding="ascii").strip()
        info = load(DATA / build / "index.json")
        print("Active index:", info["model"] or "BM25 only - run app.py ingest for hybrid search")
    except (OSError, ValueError, KeyError):
        print("Active index: unavailable - run app.py ingest")


def handler(assistant, store=None):
    index = assistant.index
    chats = store if store is not None else ChatStore()
    files = {"/pdf/" + s["book"]: index.folder / (s["book"] + ".pdf")
             for s in index.data["sources"]}
    files.update({"/": ROOT / "web/index.html", "/app.js": ROOT / "web/app.js",
                  "/style.css": ROOT / "web/style.css", "/sky.svg": ROOT / "web/sky.svg"})
    lock = threading.Lock()  # Serialize PDFium, chat storage, and JSONL writes.

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, obj, mime="application/json; charset=utf-8"):
            payload = obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(payload)

        def allowed(self):
            port = self.server.server_port
            hosts = {f"localhost:{port}", f"127.0.0.1:{port}"}
            return self.headers.get("Host") in hosts and self.headers.get("Origin") in (
                None, *("http://" + h for h in hosts))

        def do_GET(self):
            if not self.allowed():
                return self.send(403, {})
            path = urlsplit(self.path).path
            if path == "/status":
                return self.send(200, dict(cloud=assistant.cloud,
                                           mode=index.mode, strategy=index.strategy,
                                           sources=index.data["sources"],
                                           figures=sum(a["kind"] == "Figure" for _, a in index.assets)))
            if path == "/chats":
                with lock:
                    return self.send(200, {"chats": chats.list_chats()})
            if path.startswith("/chats/"):
                cid = path.removeprefix("/chats/")
                with lock:
                    chat = chats.get_chat(cid)
                if not chat:
                    return self.send(404, {"error": "Chat not found."})
                return self.send(200, chat)
            if path.startswith("/chat-image/"):
                name = path.removeprefix("/chat-image/")
                img_path = chats.image_path(name)
                if not img_path:
                    return self.send(404, {})
                return self.send(200, img_path.read_bytes(), "image/png")
            if path not in files:
                return self.send(404, {})
            file = files[path]
            mime = MIME.get(file.suffix.lower()) or mimetypes.guess_type(file)[0] or "application/octet-stream"
            return self.send(200, file.read_bytes(), mime)

        def do_DELETE(self):
            if not self.allowed():
                return self.send(403, {})
            path = urlsplit(self.path).path
            if not path.startswith("/chats/"):
                return self.send(404, {})
            cid = path.removeprefix("/chats/")
            with lock:
                deleted = chats.delete_chat(cid)
            return self.send(200 if deleted else 404, {"ok": deleted})

        def do_POST(self):
            if not self.allowed() or self.path not in ("/ask", "/chats") or self.headers.get_content_type() != "application/json":
                return self.send(403, {})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    return self.send(400, {"error": "Empty request."})
                if length > 16000:
                    return self.send(413, {"error": "Question too long."})
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError
                if self.path == "/chats":
                    with lock:
                        chat = chats.create_chat()
                    return self.send(200, chat)
                cid = body.get("chat_id") or body.get("session_id")
                if cid is not None and (not isinstance(cid, str) or not CHAT_ID_RE.fullmatch(cid)):
                    raise ValueError
                if not isinstance(body.get("question"), str):
                    raise ValueError
                if any(body.get(k, "auto") not in ("auto", "fr", "en", "ar") for k in ("language", "reply")):
                    raise ValueError
                with lock:
                    history = chats.history_for(cid) if cid else []
                    answer = assistant.answer(body["question"], body.get("language", "auto"),
                                              body.get("reply", "auto"), body.get("style", "auto"),
                                              history=history)
                    if cid or body.get("save_chat", True):
                        saved_id, saved_title = chats.append_turn(cid, answer)
                        answer["chat_id"] = saved_id
                        answer["chat_title"] = saved_title
                self.send(200, answer)
            except (ValueError, TypeError):
                self.send(400, {"error": "Check the question and selected options."})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                print(type(exc).__name__, flush=True)
                self.send(500, {"error": "Could not finish this turn. Check the server and index."})
    return Handler


def main():
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("check", help="Check local setup without making cloud requests")
    ingest = actions.add_parser("ingest")
    ingest.add_argument("--sparse", action="store_true", help="BM25 only, no Ollama needed")
    ingest.add_argument("--directory", default=PDF_DIR, help="Source folder (default: data/pdfs)")
    serve = actions.add_parser("serve")
    serve.add_argument("--cloud", action="store_true", help="Enable billable OpenRouter requests")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--winner", action="store_true", help="Use the frozen benchmark selection")
    serve.add_argument("--no-log", action="store_true")
    args = parser.parse_args()
    if args.action == "check":
        return check_setup()
    if args.action == "ingest":
        try:
            data = ingest_documents(args.directory, sparse=args.sparse)
        except ValueError as error:
            parser.error(str(error))
        print(f"{len(data['pages'])} pages in {data['seconds']} s", data["counts"])
        for warning in data["errors"]:
            print("Warning:", warning)
        return
    if not (DATA / "current").is_file():
        parser.error("Build an index with python app.py ingest or python app.py ingest --sparse")
    if args.cloud and not os.getenv("OPENROUTER_API_KEY"):
        parser.error("Set OPENROUTER_API_KEY in .env beside app.py before enabling --cloud.")
    selection = {}
    winner_path = DATA / (DATA / "current").read_text(encoding="ascii").strip() / "winner.json"
    if args.winner and not winner_path.exists():
        parser.error("Run python benchmark.py first.")
    if winner_path.exists():
        selection = load(winner_path)
    idx = Index(**selection)
    idx.check_sources()
    idx.check_model()
    assistant = Assistant(idx, args.cloud, not args.no_log)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(assistant))
    print(f"http://127.0.0.1:{server.server_port} · {idx.strategy}/{idx.mode} · "
          f"{'OpenRouter' if args.cloud else 'Source search only'}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    try:
        main()
    except models.Unavailable as error:
        raise SystemExit(str(error)) from error

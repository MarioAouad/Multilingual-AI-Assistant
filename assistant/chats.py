"""Persistent local multi-chat history store with deduplicated image storage."""
import base64
import hashlib
import json
import os
import re
import time
import uuid
from pathlib import Path

from .index import DATA

CHAT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
IMAGE_NAME_RE = re.compile(r"^[a-f0-9]{16,40}\.png$")


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _title_from(question):
    cleaned = " ".join(str(question or "").split())
    if not cleaned:
        return "New chat"
    return cleaned if len(cleaned) <= 52 else cleaned[:51].rstrip() + "…"


class ChatStore:
    def __init__(self, root=DATA):
        self.root = Path(root)
        self.file = self.root / "chats.json"
        self.images_dir = self.root / "chat_images"
        self._chats = self._load()

    def _load(self):
        if not self.file.is_file():
            return {}
        try:
            raw = json.loads(self.file.read_text(encoding="utf8"))
            if isinstance(raw, dict):
                return raw
        except (OSError, ValueError):
            pass
        return {}

    def _save(self):
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.root / f"chats-{uuid.uuid4().hex[:8]}.tmp"
        tmp.write_text(json.dumps(self._chats, ensure_ascii=False), encoding="utf8")
        os.replace(tmp, self.file)

    def _store_image(self, b64_data):
        raw = base64.b64decode(b64_data)
        name = hashlib.sha256(raw).hexdigest()[:24] + ".png"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        target = self.images_dir / name
        if not target.exists():
            target.write_bytes(raw)
        return "/chat-image/" + name

    def image_path(self, filename):
        if not IMAGE_NAME_RE.fullmatch(filename or ""):
            return None
        path = self.images_dir / filename
        return path if path.is_file() else None

    def list_chats(self):
        items = [
            {
                "id": chat["id"],
                "title": chat["title"],
                "created_at": chat["created_at"],
                "updated_at": chat["updated_at"],
                "count": len(chat.get("messages", [])),
            }
            for chat in self._chats.values()
        ]
        items.sort(key=lambda item: item["updated_at"], reverse=True)
        return items

    def create_chat(self, chat_id=None, title="New chat"):
        cid = chat_id if (chat_id and CHAT_ID_RE.fullmatch(chat_id)) else uuid.uuid4().hex[:16]
        now = _now()
        chat = {"id": cid, "title": title, "created_at": now, "updated_at": now, "messages": []}
        self._chats[cid] = chat
        self._save()
        return chat

    def get_chat(self, chat_id):
        if not chat_id or not CHAT_ID_RE.fullmatch(chat_id):
            return None
        return self._chats.get(chat_id)

    def delete_chat(self, chat_id):
        if not chat_id or chat_id not in self._chats:
            return False
        del self._chats[chat_id]
        self._save()
        return True

    def history_for(self, chat_id, limit=10):
        chat = self.get_chat(chat_id)
        if not chat:
            return []
        history = []
        for msg in chat.get("messages", [])[-limit:]:
            gen_title = next((im.get("label", "") for im in msg.get("images", [])
                              if im.get("kind") == "generated"), "")
            history.append({
                "question": msg.get("question", ""),
                "answer": msg.get("answer", ""),
                "language": msg.get("language", "en"),
                "generated_title": gen_title,
            })
        return history

    def append_turn(self, chat_id, turn):
        chat = self.get_chat(chat_id)
        if chat is None:
            chat = self.create_chat(chat_id=chat_id, title=_title_from(turn.get("question")))
        elif not chat["messages"] or chat["title"] == "New chat":
            chat["title"] = _title_from(turn.get("question"))

        stored_images = []
        for im in turn.get("images", []):
            item = {k: v for k, v in im.items() if k != "data"}
            if im.get("data"):
                try:
                    item["url"] = self._store_image(im["data"])
                except (ValueError, OSError):
                    continue
            stored_images.append(item)

        record = {
            "turn": turn.get("turn", ""),
            "question": turn.get("question", ""),
            "query": turn.get("query", ""),
            "draft": turn.get("draft", ""),
            "answer": turn.get("answer", ""),
            "language": turn.get("language", "en"),
            "reply_language": turn.get("reply_language", "en"),
            "route": turn.get("route", "text"),
            "coverage": turn.get("coverage", "missing"),
            "warnings": list(turn.get("warnings", [])),
            "sources": list(turn.get("sources", [])),
            "quotes": list(turn.get("quotes", [])),
            "images": stored_images,
            "timing": dict(turn.get("timing", {})),
            "calls_count": len(turn.get("calls", [])),
            "cost_usd": turn.get("cost_usd"),
            "plan": list(turn.get("plan", [])),
            "plan_steps": turn.get("plan_steps", 0),
            "retries": turn.get("retries", 0),
            "stop_reason": turn.get("stop_reason", ""),
            "trace": list(turn.get("trace", [])),
        }
        chat["messages"].append(record)
        chat["updated_at"] = _now()
        self._save()
        return chat["id"], chat["title"]

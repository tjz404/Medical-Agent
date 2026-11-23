"""Private, browser-owned conversation transcripts, separate from public RAG data."""

import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path


class ConversationStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY, owner TEXT NOT NULL, title TEXT NOT NULL,
                    updated REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS conversations_owner ON conversations(owner, updated);
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY, conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL, content TEXT NOT NULL, agent TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS messages_conversation ON messages(conversation_id, id);
                CREATE TABLE IF NOT EXISTS conversation_counters (
                    owner TEXT PRIMARY KEY, number INTEGER NOT NULL
                );
            """)
        self.path.chmod(0o600)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA secure_delete = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def owns(self, owner, conversation_id):
        with self.connect() as db:
            return db.execute("SELECT 1 FROM conversations WHERE owner = ? AND id = ?",
                              (owner, conversation_id)).fetchone() is not None

    def start_turn(self, owner, conversation_id, content):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if not conversation_id or not db.execute(
                "SELECT 1 FROM conversations WHERE owner = ? AND id = ?", (owner, conversation_id)
            ).fetchone():
                conversation_id = self.create_in(db, owner)
            db.execute("INSERT INTO messages (conversation_id, role, content, agent) VALUES (?, ?, ?, ?)",
                       (conversation_id, "user", content, ""))
            db.execute("UPDATE conversations SET updated = ? WHERE id = ?", (time.time(), conversation_id))
        return conversation_id

    def create_in(self, db, owner):
        db.execute("INSERT INTO conversation_counters VALUES (?, 0) ON CONFLICT DO NOTHING", (owner,))
        db.execute("UPDATE conversation_counters SET number = number + 1 WHERE owner = ?", (owner,))
        number = db.execute("SELECT number FROM conversation_counters WHERE owner = ?", (owner,)).fetchone()[0]
        conversation_id = str(uuid.uuid4())
        db.execute("INSERT INTO conversations VALUES (?, ?, ?, ?)",
                   (conversation_id, owner, f"新对话{number}", time.time()))
        return conversation_id

    def create(self, owner):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            return self.create_in(db, owner)

    def rename(self, owner, conversation_id, title):
        with self.connect() as db:
            return bool(db.execute("UPDATE conversations SET title = ? WHERE owner = ? AND id = ?",
                                   (title, owner, conversation_id)).rowcount)

    def export(self, owner, conversation_id):
        with self.connect() as db:
            conversation = db.execute("SELECT id, title, updated FROM conversations WHERE owner = ? AND id = ?",
                                      (owner, conversation_id)).fetchone()
            if conversation is None:
                return None
            messages = db.execute("SELECT role, content, agent FROM messages WHERE conversation_id = ? ORDER BY id",
                                  (conversation_id,))
            return {**dict(conversation), "messages": [dict(row) for row in messages]}

    def add_reply(self, conversation_id, content, agent):
        with self.connect() as db:
            # A conversation deleted while a response is in flight must stay deleted.
            if not db.execute("SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)).fetchone():
                return
            db.execute("INSERT INTO messages (conversation_id, role, content, agent) VALUES (?, ?, ?, ?)",
                       (conversation_id, "assistant", content, agent))
            db.execute("UPDATE conversations SET updated = ? WHERE id = ?", (time.time(), conversation_id))

    def list(self, owner):
        with self.connect() as db:
            return [dict(row) for row in db.execute(
                "SELECT id, title, updated FROM conversations WHERE owner = ? ORDER BY updated DESC", (owner,)
            )]

    def messages(self, conversation_id):
        with self.connect() as db:
            return [dict(row) for row in db.execute(
                "SELECT role, content, agent FROM messages WHERE conversation_id = ? ORDER BY id", (conversation_id,)
            )]

    def delete(self, owner, conversation_id):
        with self.connect() as db:
            if not db.execute("DELETE FROM conversations WHERE owner = ? AND id = ?",
                              (owner, conversation_id)).rowcount:
                return False
            db.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
            return True


conversation_store = ConversationStore("private/conversations.sqlite3")

"""User-owned storage, outside projects, outputs and distribution resources."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
import sqlite3
from stat import FILE_ATTRIBUTE_REPARSE_POINT
import sys
from uuid import uuid4

DEFAULTS = {
    "enabled": True,
    "name": "工作台助手",
    "avatar": "",
    "animate": True,
    "speed": 1.0,
    "direction": "auto",
    "persona": "",
    "remember": True,
    "edit": True,
    "backend": "offline",
    "model": "",
    "python": "",
    "max_tokens": 384,
    "steps": 4,
    "history_limit": 12,
}


def directory():
    from ..personal_paths import assistant_directory

    path = assistant_directory()
    if sys.platform == "win32":
        # LocalAppData inherits the Windows user profile's ACL. Reject junctions as well as symlinks.
        for folder in (path.parent, path):
            folder.mkdir(parents=True, exist_ok=True)
            if folder.lstat().st_file_attributes & FILE_ATTRIBUTE_REPARSE_POINT:
                raise OSError("智能体数据目录不能通过符号链接或目录联接重定向")
    else:
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        if path.is_symlink() or path.stat().st_uid != os.getuid():
            raise OSError("智能体数据目录须由当前用户拥有")
        path.chmod(0o700)
    return path


class PersonalStore:
    def __init__(self):
        self.root = directory()
        self.db_path = self.root / "personal.sqlite3"
        if sys.platform != "win32":
            fd = os.open(self.db_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            os.close(fd)
        with self.db() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS preferences(key TEXT PRIMARY KEY,value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY,project TEXT NOT NULL,created TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY,session TEXT NOT NULL,role TEXT NOT NULL,body TEXT NOT NULL);
            """)
        self.config = dict(DEFAULTS)
        with self.db() as db:
            self.config.update(
                {
                    k: json.loads(v)
                    for k, v in db.execute("SELECT key,value FROM preferences")
                    if k in DEFAULTS
                }
            )
        self.current = {}

    @contextmanager
    def db(self):
        if sys.platform == "win32":
            try:
                attributes = self.db_path.lstat().st_file_attributes
            except FileNotFoundError:
                pass
            else:
                if attributes & FILE_ATTRIBUTE_REPARSE_POINT:
                    raise OSError("智能体数据库不能通过符号链接重定向")
        connection = sqlite3.connect(self.db_path)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def update(self, values):
        with self.db() as db:
            db.executemany(
                "INSERT OR REPLACE INTO preferences VALUES (?,?)",
                [(k, json.dumps(v)) for k, v in values.items() if k in DEFAULTS],
            )
        self.config.update({k: v for k, v in values.items() if k in DEFAULTS})

    def sessions(self, project):
        with self.db() as db:
            return db.execute(
                "SELECT id,created FROM sessions WHERE project=? ORDER BY created DESC",
                (project,),
            ).fetchall()

    def session(self, project, new=False):
        if new or project not in self.current:
            existing = [] if new else self.sessions(project)
            if existing:
                self.current[project] = existing[0][0]
            else:
                sid = uuid4().hex
                with self.db() as db:
                    db.execute(
                        "INSERT INTO sessions VALUES (?,?,?)",
                        (sid, project, datetime.now(timezone.utc).isoformat()),
                    )
                self.current[project] = sid
        return self.current[project]

    def append(self, sid, role, text):
        if self.config["remember"]:
            with self.db() as db:
                db.execute(
                    "INSERT INTO messages(session,role,body) VALUES (?,?,?)",
                    (sid, role, text),
                )

    def history(self, sid, limit=80):
        with self.db() as db:
            rows = db.execute(
                "SELECT role,body FROM messages WHERE session=? ORDER BY id DESC LIMIT ?",
                (sid, limit),
            ).fetchall()
        return list(reversed(rows))

    def erase(self, project):
        with self.db() as db:
            db.execute("PRAGMA secure_delete=ON")
            db.execute(
                "DELETE FROM messages WHERE session IN (SELECT id FROM sessions WHERE project=?)",
                (project,),
            )
            db.execute("DELETE FROM sessions WHERE project=?", (project,))
        self.current.pop(project, None)

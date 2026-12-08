"""Edit the Markdown source referenced by an AgentSkill node."""
from pathlib import Path

from PySide6.QtCore import QIODevice, QSaveFile, QSignalBlocker, Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget

from ..recognition import MAX_MARKDOWN_BYTES, workflow_skill_path


class SkillFileEditor(QWidget):
    def __init__(self):
        super().__init__()
        self.path = None
        self.original = None
        self.drafts = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(QLabel("技能文件内容"))
        self.text = QPlainTextEdit()
        self.text.setAccessibleName("技能文件内容")
        self.text.setTabChangesFocus(True)
        self.text.setMinimumHeight(210)
        self.text.textChanged.connect(self.track_draft)
        layout.addWidget(self.text, 1)

        actions = QHBoxLayout()
        self.reload_button = QPushButton("重新读取")
        self.reload_button.clicked.connect(self.reload_file)
        self.save_button = QPushButton("保存技能文件")
        self.save_button.clicked.connect(self.save_file)
        self.save_button.setToolTip("写入源文件，引用该文件的节点会读取保存后的内容")
        actions.addStretch()
        actions.addWidget(self.reload_button)
        actions.addWidget(self.save_button)
        layout.addLayout(actions)
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.show_text(None, "", "请选择技能文件。")

    @staticmethod
    def read_file(path):
        if path.suffix.lower() != ".md" or not path.is_file():
            raise ValueError("请选择存在的 Markdown 技能文件。")
        with path.open("rb") as stream:
            content = stream.read(MAX_MARKDOWN_BYTES + 1)
        if len(content) > MAX_MARKDOWN_BYTES:
            raise ValueError("技能文件不能超过 256 KiB。")
        return content

    @staticmethod
    def plain_text(content):
        return content.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")

    def show_text(self, original, text, status):
        self.original = original
        with QSignalBlocker(self.text):
            self.text.setPlainText(text)
        self.text.setReadOnly(original is None)
        self.reload_button.setEnabled(self.path is not None)
        self.save_button.setEnabled(self.path in self.drafts)
        self.status.setText(status)

    def set_source(self, value, error=""):
        try:
            path = workflow_skill_path(value).resolve() if value else None
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            path, error = None, str(exc)
        if path is not None and path == self.path:
            return
        self.path = path
        if path is None:
            self.show_text(None, "", error or "请选择技能文件。")
        elif path in self.drafts:
            original, text = self.drafts[path]
            self.show_text(original, text, "有未保存的修改。")
        else:
            self.load_file()

    def load_file(self):
        try:
            original = self.read_file(self.path)
            self.show_text(original, self.plain_text(original), "")
        except (OSError, ValueError) as exc:
            self.show_text(None, "", f"读取失败 · {exc}")

    def track_draft(self):
        if self.original is None:
            return
        text = self.text.toPlainText()
        if text == self.plain_text(self.original):
            self.drafts.pop(self.path, None)
        else:
            self.drafts[self.path] = (self.original, text)
        pending = self.path in self.drafts
        self.save_button.setEnabled(pending)
        self.status.setText("有未保存的修改。" if pending else "")

    def reload_file(self):
        if self.path in self.drafts and QMessageBox.question(
            self, "重新读取技能文件", "放弃当前草稿并从磁盘重新读取？",
            QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel,
        ) != QMessageBox.StandardButton.Discard:
            return
        self.drafts.pop(self.path, None)
        self.load_file()

    def save_file(self):
        if self.path not in self.drafts:
            return
        original, text = self.drafts[self.path]
        try:
            if not text.strip():
                raise ValueError("技能文件不能为空。")
            if b"\r\n" in original and b"\n" not in original.replace(b"\r\n", b""):
                text = text.replace("\n", "\r\n")
            data = text.encode("utf-8-sig" if original.startswith(b"\xef\xbb\xbf") else "utf-8")
            if len(data) > MAX_MARKDOWN_BYTES:
                raise ValueError("技能文件不能超过 256 KiB。")
            if self.read_file(self.path) != original:
                raise ValueError("磁盘上的文件已更新，草稿已保留。可先复制草稿，再重新读取并合并。")
            output = QSaveFile(str(self.path))
            if not output.open(QIODevice.OpenModeFlag.WriteOnly):
                raise OSError(output.errorString())
            if output.write(data) != len(data):
                output.cancelWriting()
                raise OSError(output.errorString())
            if not output.commit():
                raise OSError(output.errorString())
        except (OSError, ValueError) as exc:
            self.status.setText(f"保存失败 · {exc}")
            return
        self.original = data
        self.drafts.pop(self.path)
        self.save_button.setEnabled(False)
        self.status.setText("技能文件已保存。")

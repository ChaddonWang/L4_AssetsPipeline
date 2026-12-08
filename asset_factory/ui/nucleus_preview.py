"""Run the shared Nucleus mesh viewer in a desktop preview tab."""
import json
import sys

from PySide6.QtCore import QProcess, QProcessEnvironment, Qt, QUrl
from PySide6.QtWidgets import QLabel, QStackedWidget

from ..nucleus import sdk_environment


class NucleusPreview(QStackedWidget):
    def __init__(self):
        super().__init__()
        self.pages = {}

    def show_source(self, node_id, uri, login):
        page = self.pages.get(node_id)
        if page is None:
            page = self.pages[node_id] = NucleusPreviewPage()
            self.addWidget(page)
        self.setCurrentWidget(page)
        page.show_source(uri, login)

    def retain(self, node_ids):
        for node_id in self.pages.keys() - node_ids:
            page = self.pages.pop(node_id)
            page.stop()
            self.removeWidget(page)
            page.deleteLater()

    def stop(self):
        self.retain(set())


class NucleusPreviewPage(QStackedWidget):
    def __init__(self):
        super().__init__()
        self.status = QLabel()
        self.status.setObjectName("info")
        self.status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status.setWordWrap(True)
        self.addWidget(self.status)
        self.web = self.process = self.source = None
        self.url = QUrl()

    def show_source(self, uri, login):
        source = (uri, tuple(login) if login else None)
        if uri and source == self.source and self.process is not None:
            return
        self.stop()
        if not uri:
            self.show_status("连接 OmniPath 的 omni_path 输出。")
            return
        if self.web is None:
            try:
                from PySide6.QtWebEngineWidgets import QWebEngineView
            except (ImportError, OSError):
                self.show_status("无法加载 Qt WebEngine，请检查 PySide6 安装。")
                return
            self.web = QWebEngineView(self)
            self.web.page().setBackgroundColor(self.palette().window().color())
            self.web.loadFinished.connect(self.page_loaded)
            self.addWidget(self.web)

        self.source = source
        self.show_status("正在启动 Nucleus 网格预览…")
        process = QProcess(self)
        self.process = process
        process.setProcessChannelMode(QProcess.ProcessChannelMode.ForwardedErrorChannel)
        environment = QProcessEnvironment()
        for key, value in sdk_environment().items():
            environment.insert(key, value)
        process.setProcessEnvironment(environment)
        process.readyReadStandardOutput.connect(lambda: self.read_endpoint(process))
        process.errorOccurred.connect(lambda error: self.process_failed(process)
                                      if error == QProcess.ProcessError.FailedToStart else None)
        process.finished.connect(lambda *_: self.process_failed(process))
        args = ["-m", "tools.nucleus_preview.server", "--embedded", "--port", "0", "--root", uri]
        if login:
            args.append("--credentials-stdin")
            process.started.connect(lambda: process.write(json.dumps(login).encode("utf-8")))
        process.started.connect(process.closeWriteChannel)
        process.start(sys.executable, args)

    def show_status(self, text):
        self.status.setText(text)
        self.setCurrentWidget(self.status)

    def read_endpoint(self, process):
        prefix = "Nucleus Preview: "
        while process.canReadLine():
            line = bytes(process.readLine()).decode("utf-8", errors="replace").strip()
            if process != self.process or not line.startswith(prefix):
                continue
            url = QUrl(line[len(prefix):])
            if url.scheme() == "http" and url.host() == "127.0.0.1" and url.port() > 0:
                url.setPath("/")
                self.url = url
                self.web.load(url)

    def page_loaded(self, ok):
        if self.url.isEmpty() or self.web.url() != self.url:
            return
        if ok:
            self.setCurrentWidget(self.web)
        else:
            self.source = None
            self.show_status("无法打开预览页面。请重新选择 OmniLibPreview 节点。")

    def process_failed(self, process):
        if process == self.process:
            self.process = None
            self.url = QUrl()
            self.show_status("Nucleus 预览服务已退出。请重新选择 OmniLibPreview 节点。")
        process.deleteLater()

    def stop(self):
        self.source = None
        if not self.url.isEmpty():
            self.url = QUrl()
            self.web.setUrl(QUrl("about:blank"))
        if self.process is not None:
            process, self.process = self.process, None
            process.kill()
            process.waitForFinished(500)

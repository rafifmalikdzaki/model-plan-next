"""Portable static reports and a loopback file picker for native artifacts."""

from __future__ import annotations

import json
import os
import tempfile
import sysconfig
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from urllib.parse import unquote, urlsplit

from .artifacts import inspect_model_file


def report_html(record: dict | None, *, local: bool = False) -> str:
    template = files("model_plan").joinpath("artifact-view.html").read_text(encoding="utf-8")
    raw = json.dumps(record, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    raw = raw.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    if local:
        template = template.replace('<html lang="en">', '<html lang="en" data-local="true">', 1)
    marker = '<script type="application/json" id="artifact-data">null</script>'
    return template.replace(marker, marker.replace(">null<", ">" + raw + "<"), 1)


def write_html(path: Path, html: str) -> Path:
    path = path.expanduser()
    if path.suffix.lower() != ".html":
        raise ValueError("Viewer output must be an .html file")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(html)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path.resolve()


def viewer_server(port: int, record: dict | None = None) -> ThreadingHTTPServer:
    page = report_html(record, local=True).encode("utf-8")
    docs = Path(__file__).resolve().parents[1] / "docs"
    if not (docs / "designs/preview.html").is_file():
        docs = Path(sysconfig.get_path("data")) / "share/model-plan"
    home = (docs / "designs/preview.html").read_text(encoding="utf-8")
    home = home.replace("<html", "<html data-model-plan-local", 1)
    if record is not None:
        home = home.replace('"#model=unet&view=overview"', '"#model=unet&view=overview&panel=model-file"', 1)
    pages = {
        "/": home.encode("utf-8"),
        "/docs/designs/preview.html": home.encode("utf-8"),
        "/designs/preview.html": home.encode("utf-8"),
        "/index.html": (docs / "index.html").read_bytes(),
        "/model_plan/artifact-view.html": page,
        "/model_plan/capture-view.html": files("model_plan").joinpath("capture-view.html").read_bytes(),
    }
    for name in ("residual.html", "pytorch-unet.html"):
        pages["/examples/" + name] = (docs / "examples" / name).read_bytes()


    class Handler(BaseHTTPRequestHandler):
        def respond(self, status: int, mime: str, data: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
                self.send_error(403)
            elif urlsplit(self.path).path == "/examples/workspace.png":
                self.respond(200, "image/png", (docs / "examples/workspace.png").read_bytes())
            elif urlsplit(self.path).path in pages:
                self.respond(200, "text/html; charset=utf-8", pages[urlsplit(self.path).path])
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            host = f"127.0.0.1:{self.server.server_port}"
            if (self.headers.get("Host") != host or self.headers.get("Origin", f"http://{host}") != f"http://{host}"
                    or self.headers.get("X-Model-Plan-Upload") != "1"):
                self.send_error(403)
                return
            pathname = unquote(urlsplit(self.path).path)
            name = pathname.removeprefix("/inspect/")
            if not pathname.startswith("/inspect/") or not name or name in (".", "..") or any(c in name for c in ("/", "\\", "\0")):
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", ""))
                if not 0 < size <= 512 * 1024 * 1024:
                    raise ValueError("Browser uploads must be 1 byte to 512 MiB. Use open-model for larger local files.")
                with tempfile.TemporaryDirectory(prefix="model-plan-file-") as tmp:
                    source = Path(tmp) / name
                    with source.open("wb") as stream:
                        while size:
                            chunk = self.rfile.read(min(size, 1024 * 1024))
                            if not chunk:
                                raise ValueError("Incomplete upload")
                            stream.write(chunk)
                            size -= len(chunk)
                    metadata = inspect_model_file(source)
                self.respond(200, "application/json", json.dumps(metadata, allow_nan=False).encode())
            except (ValueError, OSError, ImportError, RuntimeError) as exc:
                self.respond(400, "application/json", json.dumps({"error": str(exc)}).encode())

        def log_message(self, *_args) -> None:
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)

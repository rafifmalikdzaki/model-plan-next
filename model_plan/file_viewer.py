"""Portable static reports and a loopback file picker for native artifacts."""

from __future__ import annotations

import json
import os
import re
import stat
import tempfile
import sysconfig
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, unquote, urlencode, urlsplit

from .artifacts import inspect_model_file
from .store import DIGEST, default_store, evidence_uri, load_bytes, load_capture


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


def workspace_docs() -> Path:
    docs = Path(__file__).resolve().parents[1] / "docs"
    if (docs / "designs/preview.html").is_file():
        return docs
    return Path(sysconfig.get_path("data")) / "share/model-plan"


def capture_report_html(store: Path, digest: str) -> str:
    template = files("model_plan").joinpath("capture-view.html").read_text(encoding="utf-8")
    marker = '<script type="application/json" id="capture-data">null</script>'
    if template.count(marker) != 1:
        raise ValueError("Viewer template is missing its capture-data marker")
    payload = json.dumps({"digest": digest, "captureJSON": load_bytes(store, digest).decode("utf-8")},
                         ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return template.replace(marker, marker.replace(">null<", ">" + payload + "<"))


def investigation_report_html(uri: str, record: dict) -> str:
    def link(address: str, label: str) -> str:
        href = "/evidence?" + urlencode({"uri": address})
        return f'<a href="{escape(href, quote=True)}">{escape(label)}</a>'

    labels = {"baseline": "Baseline", "zero_skip": "Skip input zeroed", "zero_decoder": "Decoder input zeroed"}

    def name(arm_id: str) -> str:
        site, _, key = arm_id.rpartition(".")
        return (site + " · " if site else "") + labels.get(key, key)

    arm = record.get("arm")
    title = name(arm) if arm else "Matched branch replay"
    navigation = [link(uri.split("/arms/")[0], "Investigation")] if arm else []
    capture = record.get("captureUri") or record.get("comparison", {}).get("uri")
    if capture:
        navigation.append(link(capture, "Inspect captured merge"))
    if arm and record["baselineUri"] != uri:
        navigation.append(link(record["baselineUri"], "Inspect baseline"))
    rows = [record] if arm else [item for item in record.get("arms", []) if isinstance(item, dict)]
    table = ""
    if rows:
        body = []
        for row in rows:
            label = name(row["arm"])
            cells = [escape(label) if arm else link(row["uri"], label)]
            cells.extend(escape(format(row[k], ".7g")) for k in ("loss", "lossDelta", "logitDeltaRms"))
            cells.append(escape(format(row["changedPixelFraction"], ".3%")))
            body.append("<tr><th scope='row'>" + cells[0] + "</th><td>" + "</td><td>".join(cells[1:]) + "</td></tr>")
        table = ("<div class='scroll'><table><caption>Matched forwards</caption><thead><tr><th>Arm</th><th>Loss</th>"
                 "<th>Loss change</th><th>Logit change RMS</th><th>Pixels changing class</th></tr></thead>"
                 "<tbody>" + "".join(body) + "</tbody></table></div>")
    context = " · ".join(str(x) for x in (record.get("layer"), record.get("lossId") if arm else record.get("loss"),
                                           record.get("status")) if x)
    message = record.get("reason") or record.get("nextTest") or ""
    data = escape(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False))
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)} · Model Plan</title><style>
:root{{color-scheme:light dark;font:16px/1.5 system-ui}}body{{max-width:68rem;margin:auto;padding:clamp(1rem,5vw,4rem)}}
nav{{display:flex;flex-wrap:wrap;gap:1rem}}a{{color:LinkText}}h1{{margin-bottom:.25rem}}.scroll,pre{{overflow:auto}}
table{{border-collapse:collapse;width:100%}}th,td{{padding:.65rem;text-align:right;border-bottom:1px solid GrayText}}
td{{font-variant-numeric:tabular-nums}}th:first-child,caption{{text-align:left}}caption{{font-weight:600}}details{{margin:1.5rem 0}}
</style></head><body><nav><a href="/">Workspace</a>{' '.join(navigation)}</nav><main><h1>{escape(title)}</h1>
<p>{escape(context)}</p><p>{escape(message)}</p>{table}<details><summary>Exact evidence record</summary><pre>{data}</pre></details>
</main></body></html>"""


def _capture_stamp(path: Path) -> tuple[int, int, int, int, int] | None:
    info = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode):
        return None
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def viewer_server(port: int, record: dict | None = None, *, store: Path | None = None) -> ThreadingHTTPServer:
    store = default_store() if store is None else store
    page = report_html(record, local=True).encode("utf-8")
    docs = workspace_docs()
    home = (docs / "designs/preview.html").read_text(encoding="utf-8")
    home = home.replace("<html", "<html data-model-plan-local", 1)
    if record is not None:
        home = home.replace('"#model=unet&view=overview"', '"#model=unet&view=overview&panel=model-file"', 1)
    workspace_paths = {"/", "/docs/designs/preview.html", "/designs/preview.html", "/index.html"}
    pages = {
        "/model_plan/artifact-view.html": page,
        "/model_plan/capture-view.html": files("model_plan").joinpath("capture-view.html").read_bytes(),
    }
    for name in ("residual.html", "pytorch-unet.html"):
        pages["/examples/" + name] = (docs / "examples" / name).read_bytes()

    for path in ("/model_plan/capture-view.html", "/examples/pytorch-unet.html"):
        pages[path] = pages[path].replace(b"<html ", b"<html data-model-plan-local ", 1)

    architecture_cache: dict[str, tuple[tuple[int, int, int, int, int], str | None]] = {}
    architecture_lock = Lock()

    def architecture_links() -> str:
        with architecture_lock:
            links = []
            seen = set()
            for path in sorted(store.glob("*.json")):
                digest = path.stem
                if not DIGEST.fullmatch(digest):
                    continue
                try:
                    stamp = _capture_stamp(path)
                    if stamp is None:
                        continue
                    cached = architecture_cache.get(digest)
                    if cached is None or cached[0] != stamp:
                        model = None
                        try:
                            capture = load_capture(store, digest)
                            if capture["provenance"].get("view") == "architecture":
                                model = re.sub(r"[\ud800-\udfff]", "\ufffd", capture["model"]) or digest
                        except (ValueError, OverflowError, RecursionError):
                            pass
                        if _capture_stamp(path) != stamp:
                            continue
                        cached = architecture_cache[digest] = stamp, model
                    seen.add(digest)
                    model = cached[1]
                    if model is not None:
                        href = "/evidence?" + urlencode({"uri": evidence_uri(digest)})
                        links.append(f'<a data-architecture="{digest}" href="{escape(href, quote=True)}">{escape(model)}</a>')
                except OSError:
                    continue
            for digest in architecture_cache.keys() - seen:
                del architecture_cache[digest]
            return "".join(links)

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
            elif urlsplit(self.path).path == "/evidence":
                self.show_evidence()
            elif urlsplit(self.path).path in workspace_paths:
                self.show_workspace()
            elif urlsplit(self.path).path == "/examples/workspace.png":
                self.respond(200, "image/png", (docs / "examples/workspace.png").read_bytes())
            elif urlsplit(self.path).path in pages:
                self.respond(200, "text/html; charset=utf-8", pages[urlsplit(self.path).path])
            else:
                self.send_error(404)

        def show_workspace(self) -> None:
            html = home.replace("<!-- saved-architecture-links -->", architecture_links(), 1)
            self.respond(200, "text/html; charset=utf-8", html.encode("utf-8"))

        def show_evidence(self) -> None:
            from .investigation import read_evidence

            try:
                uris = parse_qs(urlsplit(self.path).query).get("uri", [])
                if len(uris) != 1:
                    raise ValueError("Supply one evidence URI")
                uri = uris[0]
                evidence = read_evidence(store, uri)
                address = urlsplit(uri)
                if address.netloc == "capture":
                    digest = address.path.split("/")[1]
                    html = capture_report_html(store, digest).replace("<html ", "<html data-model-plan-local ", 1)
                else:
                    html = investigation_report_html(uri, evidence)
                self.respond(200, "text/html; charset=utf-8", html.encode())
            except (ValueError, OSError) as exc:
                self.send_error(404, "Evidence unavailable", str(exc))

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

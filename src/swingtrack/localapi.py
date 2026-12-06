"""Local JSON HTTP server and stdio MCP server over one set of tools. Standard library only.

Both servers expose the same tools (see tools.py). Neither writes files: every tool returns its result as JSON.

HTTP (`swingtrack serve`), bound to 127.0.0.1 only:
    GET  /health                -> {"ok": true, "name", "version"}
    GET  /v1/tools              -> {"tools": [{name, description, input_schema}]}
    GET  /v1/schemas/<name>     -> a bundled JSON schema (e.g. track.v1)
    POST /v1/tools/<name>       JSON body = the tool's arguments -> {"ok": true, "result": {...}}
    errors                      -> {"schema": "swingtrack/error.v1", "ok": false, "error": {kind, message, hint,
                                   exit_code}} with HTTP 400 (bad input), 404, 413 (body too big), 422 (no swing),
                                   503 (setup) or 500
Requests whose Host header is not a loopback name, or that carry a non-loopback Origin (a web page in a browser),
are refused with 403, so a website cannot reach the server through the browser.

MCP (`swingtrack mcp`): JSON-RPC 2.0, one message per line on stdin/stdout (the MCP stdio transport). Methods:
initialize, notifications/initialized, ping, tools/list, tools/call. Tool failures come back as a result with
isError true and the error text (kind and hint included), as MCP expects.
"""

from __future__ import annotations

import contextlib
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

MCP_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
LOOPBACK = {"127.0.0.1", "localhost", "::1", "[::1]"}
MAX_BODY = 256 * 1024 * 1024


@dataclass
class Tool:
    name: str
    title: str
    description: str
    input_schema: dict
    handler: Callable[[dict], Any]
    read_only: bool = True


@dataclass
class Service:
    name: str
    version: str
    instructions: str
    tools: list
    classify: Callable  # exception -> error with .code/.kind/.message/.hint/.as_dict()
    error_doc: Callable  # error -> JSON body
    schema: Callable[[str], dict] | None = None
    by_name: dict = field(init=False)

    def __post_init__(self):
        self.by_name = {t.name: t for t in self.tools}

    def call(self, name, args):
        tool = self.by_name.get(name)
        if tool is None:
            raise LookupError(f"unknown tool {name!r}; tools: {', '.join(self.by_name)}")
        if not isinstance(args, dict):
            raise ValueError("tool arguments must be a JSON object")
        with contextlib.redirect_stdout(sys.stderr):  # nothing a tool prints may reach a protocol stream
            return tool.handler(args)


# ------------------------------------------------------------------------------------------------- HTTP
HTTP_STATUS = {0: 200, 1: 500, 2: 400, 3: 422, 4: 503, 5: 502}


def _host_ok(value):
    if not value:
        return False
    host = urlparse("//" + value).hostname or ""
    return host in LOOPBACK or f"[{host}]" in LOOPBACK


def make_http_server(service, port=8765, host="127.0.0.1", quiet=False):
    if host not in LOOPBACK:
        raise ValueError(f"the local server only binds to loopback (127.0.0.1, ::1), not {host!r}")

    class Handler(BaseHTTPRequestHandler):
        server_version = f"{service.name}/{service.version}"

        def log_message(self, format, *args):  # noqa: A002 - the base class names it so
            if not quiet:
                sys.stderr.write(f"{self.address_string()} - {format % args}\n")

        def _send(self, status, body):
            data = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _fail(self, exc, status=None):
            err = service.classify(exc)
            self._send(status or HTTP_STATUS.get(err.code, 500), service.error_doc(err))

        def _guard(self):
            origin = self.headers.get("Origin")
            if not _host_ok(self.headers.get("Host")) or (origin and not _host_ok(urlparse(origin).netloc)):
                self._fail(PermissionError("requests must come from this computer (loopback Host and Origin)"), 403)
                return False
            return True

        def do_GET(self):  # noqa: N802
            if not self._guard():
                return
            path = urlparse(self.path).path.rstrip("/")
            if path in ("", "/health"):
                return self._send(200, {"ok": True, "name": service.name, "version": service.version})
            if path == "/v1/tools":
                tools = [{"name": t.name, "description": t.description, "input_schema": t.input_schema}
                         for t in service.tools]  # fmt: skip
                return self._send(200, {"ok": True, "tools": tools})
            if path.startswith("/v1/schemas/") and service.schema:
                try:
                    return self._send(200, service.schema(path.rsplit("/", 1)[1]))
                except Exception as exc:  # noqa: BLE001
                    return self._fail(exc, 404)
            self._fail(LookupError(f"no such endpoint: GET {path}"), 404)

        def do_POST(self):  # noqa: N802
            if not self._guard():
                return
            path = urlparse(self.path).path.rstrip("/")
            if not path.startswith("/v1/tools/"):
                return self._fail(LookupError(f"no such endpoint: POST {path}"), 404)
            name = path.rsplit("/", 1)[1]
            if name not in service.by_name:
                return self._fail(LookupError(f"unknown tool {name!r}"), 404)
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                return self._fail(ValueError(f"request body too large ({n} bytes)"), 413)
            try:
                args = json.loads(self.rfile.read(n) or b"{}")
                result = service.call(name, args)
            except Exception as exc:  # noqa: BLE001 - every failure becomes a JSON error body
                return self._fail(exc)
            self._send(200, {"ok": True, "result": result})

    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    srv.request_queue_size = 64
    return srv


def serve_http(service, port=8765, host="127.0.0.1"):
    srv = make_http_server(service, port, host)
    print(f"{service.name} {service.version} serving on http://{host}:{srv.server_address[1]}/  (Ctrl+C to stop)",
          file=sys.stderr, flush=True)  # fmt: skip
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


# -------------------------------------------------------------------------------------------------- MCP
def _mcp_tool(t):
    return {
        "name": t.name,
        "title": t.title,
        "description": t.description,
        "inputSchema": t.input_schema,
        "annotations": {"title": t.title, "readOnlyHint": t.read_only, "destructiveHint": False,
                        "openWorldHint": False},
    }  # fmt: skip


def handle_mcp(service, msg):
    """One JSON-RPC message -> response dict, or None for notifications."""
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or "method" not in msg:
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "invalid request"}}
    mid, method, params = msg.get("id"), msg["method"], msg.get("params") or {}
    if "id" not in msg:  # notification (notifications/initialized, cancelled, ...)
        return None

    def ok(result):
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    if method == "initialize":
        asked = params.get("protocolVersion")
        return ok({
            "protocolVersion": asked if asked in MCP_PROTOCOL_VERSIONS else MCP_PROTOCOL_VERSIONS[0],
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": service.name, "version": service.version},
            "instructions": service.instructions,
        })  # fmt: skip
    if method == "ping":
        return ok({})
    if method == "tools/list":
        return ok({"tools": [_mcp_tool(t) for t in service.tools]})
    if method == "tools/call":
        name = params.get("name")
        if name not in service.by_name:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": f"unknown tool: {name}"}}
        try:
            result = service.call(name, params.get("arguments") or {})
        except Exception as exc:  # noqa: BLE001
            err = service.classify(exc)
            text = f"{err.message} [kind: {err.kind}] hint: {err.hint}"
            return ok({"content": [{"type": "text", "text": text}], "isError": True})
        structured = result if isinstance(result, dict) else {"result": result}
        return ok({"content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
                   "structuredContent": structured, "isError": False})  # fmt: skip
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"method not found: {method}"}}


def serve_mcp(service, stdin=None, stdout=None):
    """Run the MCP stdio loop until stdin closes."""
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
        else:
            if isinstance(msg, list):  # JSON-RPC batch (older protocol versions)
                reply = [r for r in (handle_mcp(service, m) for m in msg) if r is not None] or None
            else:
                reply = handle_mcp(service, msg)
        if reply is not None:
            stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
            stdout.flush()
    return 0

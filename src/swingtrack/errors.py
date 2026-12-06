"""Exit codes and errors with a one-line hint, shared by the CLI, the HTTP server and the MCP server.

Exit codes (stable):

    0  success
    1  unexpected error (file I/O, a bug)
    2  usage error or invalid input (bad arguments, a document that does not validate, bad JSON)
    4  setup not ready: no released model yet, a missing optional extra, a missing model file
    5  network or download failure (model download only; nothing else uses the network)
"""

from __future__ import annotations

OK = 0
ERROR = 1
USAGE = 2
SETUP = 4
NETWORK = 5

EXIT_CODES = {
    OK: "success",
    ERROR: "unexpected error",
    USAGE: "usage error or invalid input",
    SETUP: "setup not ready (see `swingtrack doctor`)",
    NETWORK: "network or download failure",
}

ERROR_SCHEMA = "swingtrack/error.v1"


class SwingTrackError(Exception):
    def __init__(self, message, *, code=ERROR, kind="error", hint=None):
        super().__init__(message)
        self.message = str(message)
        self.code = code
        self.kind = kind
        self.hint = hint

    def as_dict(self):
        return {"kind": self.kind, "message": self.message, "hint": self.hint, "exit_code": self.code}


def classify(exc) -> SwingTrackError:
    import json
    import urllib.error

    from .models import MODEL_ENV, ModelNotReleased

    if isinstance(exc, SwingTrackError):
        return exc
    msg = str(exc) or exc.__class__.__name__
    if isinstance(exc, ModelNotReleased):
        return SwingTrackError(msg, code=SETUP, kind="model_not_released",
                               hint="No clubhead weights are published yet; watch the project's releases.")  # fmt: skip
    if isinstance(exc, ImportError) and "swingtrack[" in msg:
        extra = msg.split("swingtrack[", 1)[1].split("]", 1)[0]
        return SwingTrackError(msg, code=SETUP, kind="missing_extra", hint=f'pip install "swingtrack[{extra}]"')
    if isinstance(exc, NotImplementedError):
        return SwingTrackError(msg, code=SETUP, kind="not_implemented",
                               hint="This skeleton release has the track format and model plumbing only.")  # fmt: skip
    if isinstance(exc, (urllib.error.URLError, TimeoutError, ConnectionError)):
        return SwingTrackError(msg, code=NETWORK, kind="network", hint="Check the connection and retry.")
    if isinstance(exc, json.JSONDecodeError):
        return SwingTrackError(msg, code=USAGE, kind="invalid_json", hint="The file is not valid JSON.")
    if isinstance(exc, FileNotFoundError):
        if MODEL_ENV in msg or "model not found" in msg:
            return SwingTrackError(msg, code=SETUP, kind="model_missing", hint=f"Fix or unset {MODEL_ENV}.")
        return SwingTrackError(msg, code=ERROR, kind="file_not_found", hint="Check the path.")
    if isinstance(exc, OSError) and "checksum mismatch" in msg:
        return SwingTrackError(msg, code=NETWORK, kind="checksum", hint="Retry: `swingtrack model download --force`.")
    if isinstance(exc, ValueError):
        return SwingTrackError(msg, code=USAGE, kind="invalid_input", hint="Check the input against the schema.")
    if isinstance(exc, OSError):
        return SwingTrackError(msg, code=ERROR, kind="os_error", hint="Check the path and permissions.")
    return SwingTrackError(msg, code=ERROR, kind="error", hint="Run `swingtrack doctor` and retry.")


def error_doc(err):
    from . import __version__

    return {"schema": ERROR_SCHEMA, "ok": False, "version": __version__, "error": err.as_dict()}

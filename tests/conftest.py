"""Offline test guard.

Every test runs with outbound network disabled: any attempt to open a socket
connection to a non-local address raises ``NetworkBlocked``.  This makes an
accidental live API call (or tokenizer download) fail loudly instead of
silently spending money.  The tokenizer must be pre-cached
(``dg doctor --warm-tokenizer``).
"""

from __future__ import annotations

import os
import socket
import tempfile
from pathlib import Path

import pytest

# Root pytest's numbered per-run temp dirs inside the repo (.pytest_tmp/ is
# gitignored).  Some sandboxed Windows accounts cannot write the system temp
# folder, and a fixed --basetemp is wiped by concurrent runs.
_TMP_ROOT = Path(__file__).resolve().parents[1] / ".pytest_tmp"
_TMP_ROOT.mkdir(exist_ok=True)
tempfile.tempdir = str(_TMP_ROOT)
os.environ.setdefault("PYTEST_DEBUG_TEMPROOT", str(_TMP_ROOT))


class NetworkBlocked(RuntimeError):
    pass


_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex
_real_create_connection = socket.create_connection
_real_getaddrinfo = socket.getaddrinfo

_LOCAL = {"127.0.0.1", "::1", "localhost"}


def _is_local(address) -> bool:
    if isinstance(address, tuple) and address:
        return str(address[0]) in _LOCAL
    if isinstance(address, (str, bytes)):  # AF_UNIX
        return True
    return False


def _guard_connect(self, address):
    if not _is_local(address):
        raise NetworkBlocked(f"network access attempted in offline test: {address!r}")
    return _real_connect(self, address)


def _guard_connect_ex(self, address):
    if not _is_local(address):
        raise NetworkBlocked(f"network access attempted in offline test: {address!r}")
    return _real_connect_ex(self, address)


def _guard_create_connection(address, *args, **kwargs):
    if not _is_local(address):
        raise NetworkBlocked(f"network access attempted in offline test: {address!r}")
    return _real_create_connection(address, *args, **kwargs)


def _guard_getaddrinfo(host, *args, **kwargs):
    if host not in _LOCAL and host is not None:
        raise NetworkBlocked(f"DNS lookup attempted in offline test: {host!r}")
    return _real_getaddrinfo(host, *args, **kwargs)


@pytest.fixture(autouse=True)
def _block_network(monkeypatch):
    monkeypatch.setattr(socket.socket, "connect", _guard_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _guard_connect_ex)
    monkeypatch.setattr(socket, "create_connection", _guard_create_connection)
    monkeypatch.setattr(socket, "getaddrinfo", _guard_getaddrinfo)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    yield

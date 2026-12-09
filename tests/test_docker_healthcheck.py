"""The image's HEALTHCHECK reaches the listener PrivAiTe actually starts.

Enterprise mode outside loopback requires TLS, and the probe only spoke HTTP:
the container served requests and was reported unhealthy. The command is read
from the Dockerfile and run here against a plain and a TLS listener.
"""

from __future__ import annotations

import datetime
import re
import shutil
import ssl
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("curl") is None, reason="curl is not installed")


def _command() -> str:
    dockerfile = (REPO_ROOT / "Dockerfile").read_text()
    match = re.search(r"^HEALTHCHECK[^\n]*\\\n\s+CMD (.+)$", dockerfile, re.MULTILINE)
    assert match, "no HEALTHCHECK command in the Dockerfile"
    return match.group(1)


def _self_signed(folder: Path) -> tuple[Path, Path]:
    """A certificate for another name than localhost, like an operator's."""
    x509 = pytest.importorskip("cryptography.x509")
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "privaite.internal")])
    now = datetime.datetime.now(datetime.UTC)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=1))
        .sign(key, hashes.SHA256())
    )
    cert_path, key_path = folder / "cert.pem", folder / "key.pem"
    cert_path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return cert_path, key_path


class _Ready(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler's name)
        self.send_response(self.server.status if self.path == "/ready" else 404)  # type: ignore[attr-defined]
        self.send_header("content-length", "0")
        self.end_headers()

    def log_message(self, *args: object) -> None:
        """Keep the test output clean."""


@pytest.fixture
def listener(tmp_path):
    servers: list[ThreadingHTTPServer] = []

    def start(*, tls: bool, status: int = 200) -> int:
        server = ThreadingHTTPServer(("127.0.0.1", 0), _Ready)
        server.status = status  # type: ignore[attr-defined]
        if tls:
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(*_self_signed(tmp_path))
            server.socket = context.wrap_socket(server.socket, server_side=True)
        Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return int(server.server_address[1])

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def _probe(port: int) -> int:
    command = _command()
    assert "8400" in command
    done = subprocess.run(
        ["sh", "-c", command.replace("8400", str(port))], capture_output=True, timeout=30
    )
    return done.returncode


@pytest.mark.parametrize("tls", [False, True])
def test_the_healthcheck_passes_on_a_ready_listener(listener, tls) -> None:
    assert _probe(listener(tls=tls)) == 0


@pytest.mark.parametrize("tls", [False, True])
def test_the_healthcheck_fails_while_the_engine_is_not_ready(listener, tls) -> None:
    assert _probe(listener(tls=tls, status=503)) != 0

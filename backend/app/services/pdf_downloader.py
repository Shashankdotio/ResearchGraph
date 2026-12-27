import ipaddress
import socket
from pathlib import Path
from urllib.parse import urlsplit

import httpx


MAX_DOWNLOAD_SIZE = 20 * 1024 * 1024
DOWNLOAD_CHUNK_SIZE = 256 * 1024


class PDFDownloadError(Exception):
    """Raised when a verified PDF source cannot be downloaded safely."""


def validate_public_https_url(url: str) -> None:
    """Reject non-HTTPS and private or otherwise non-public destinations."""
    parsed = urlsplit(url)

    if parsed.scheme != "https" or not parsed.hostname:
        raise PDFDownloadError("The verified PDF URL must use HTTPS.")

    if parsed.username or parsed.password:
        raise PDFDownloadError("URLs containing embedded credentials are not allowed.")

    if parsed.port not in (None, 443):
        raise PDFDownloadError("Only the standard HTTPS port is allowed.")

    hostname = parsed.hostname.rstrip(".").lower()
    if hostname in {"localhost", "localhost.localdomain"}:
        raise PDFDownloadError("Local network destinations are not allowed.")

    try:
        addresses = {
            item[4][0]
            for item in socket.getaddrinfo(
                hostname, 443, type=socket.SOCK_STREAM
            )
        }
    except socket.gaierror as exc:
        raise PDFDownloadError("The PDF source hostname could not be resolved.") from exc

    if not addresses:
        raise PDFDownloadError("The PDF source hostname has no resolved address.")

    for address in addresses:
        ip = ipaddress.ip_address(address)
        if not ip.is_global:
            raise PDFDownloadError("Private or non-public network destinations are not allowed.")


def download_verified_pdf(url: str, destination: Path) -> int:
    """Stream a PDF to disk without following redirects or exceeding the size limit."""
    validate_public_https_url(url)
    total_size = 0
    signature = bytearray()

    try:
        with httpx.Client(
            timeout=httpx.Timeout(30.0, connect=10.0),
            follow_redirects=False,
            trust_env=False,
        ) as client:
            with client.stream("GET", url, headers={"User-Agent": "ResearchGraph/0.1"}) as response:
                if response.status_code != 200:
                    raise PDFDownloadError(
                        f"PDF source returned HTTP {response.status_code}; redirects are not followed."
                    )

                content_length = response.headers.get("content-length")
                if content_length:
                    try:
                        if int(content_length) > MAX_DOWNLOAD_SIZE:
                            raise PDFDownloadError("PDF exceeds the 20 MB download limit.")
                    except ValueError:
                        raise PDFDownloadError("PDF source returned an invalid Content-Length.")

                with destination.open("wb") as output:
                    for chunk in response.iter_bytes(DOWNLOAD_CHUNK_SIZE):
                        if not chunk:
                            continue

                        total_size += len(chunk)
                        if total_size > MAX_DOWNLOAD_SIZE:
                            raise PDFDownloadError("PDF exceeds the 20 MB download limit.")

                        if len(signature) < 5:
                            signature.extend(chunk[: 5 - len(signature)])

                        output.write(chunk)

        if bytes(signature) != b"%PDF-":
            raise PDFDownloadError("The verified source did not return a valid PDF.")

        return total_size

    except PDFDownloadError:
        destination.unlink(missing_ok=True)
        raise
    except httpx.HTTPError as exc:
        destination.unlink(missing_ok=True)
        raise PDFDownloadError("Unable to retrieve the verified PDF source.") from exc
    except Exception:
        destination.unlink(missing_ok=True)
        raise

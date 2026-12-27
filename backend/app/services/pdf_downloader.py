import ipaddress
import socket
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import httpx


MAX_DOWNLOAD_SIZE = 20 * 1024 * 1024
DOWNLOAD_CHUNK_SIZE = 256 * 1024
MAX_REDIRECTS = 3
MDPI_SOURCE_HOSTS = {"mdpi.com"}
MDPI_CDN_HOST = "mdpi-res.com"
REDIRECT_STATUSES = {301, 302, 303, 307, 308}


class PDFDownloadError(Exception):
    """Raised when a verified PDF source cannot be downloaded safely."""


def validate_public_https_url(url: str) -> None:
    """Reject non-HTTPS and private or otherwise non-public destinations."""
    parsed = urlsplit(url)

    if parsed.scheme != "https" or not parsed.hostname:
        raise PDFDownloadError("The verified PDF URL must use HTTPS.")

    if parsed.username or parsed.password:
        raise PDFDownloadError("URLs containing embedded credentials are not allowed.")

    try:
        port = parsed.port
    except ValueError as exc:
        raise PDFDownloadError("The PDF URL contains an invalid port.") from exc

    if port not in (None, 443):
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


def _is_allowed_redirect(source_url: str, destination_url: str) -> bool:
    """Allow same-host redirects and MDPI's documented publisher-to-CDN redirect."""
    source_host = (urlsplit(source_url).hostname or "").rstrip(".").lower()
    destination_host = (urlsplit(destination_url).hostname or "").rstrip(".").lower()

    if source_host == destination_host:
        return True

    is_mdpi_source = source_host in MDPI_SOURCE_HOSTS or any(
        source_host.endswith(f".{domain}") for domain in MDPI_SOURCE_HOSTS
    )
    is_mdpi_cdn = destination_host == MDPI_CDN_HOST or destination_host.endswith(
        f".{MDPI_CDN_HOST}"
    )
    return is_mdpi_source and is_mdpi_cdn


def download_verified_pdf(url: str, destination: Path) -> int:
    """Stream a verified PDF, following only bounded and explicitly trusted redirects."""
    total_size = 0
    signature = bytearray()
    current_url = url

    try:
        with httpx.Client(
            timeout=httpx.Timeout(30.0, connect=10.0),
            follow_redirects=False,
            trust_env=False,
        ) as client:
            for redirect_count in range(MAX_REDIRECTS + 1):
                validate_public_https_url(current_url)

                with client.stream(
                    "GET",
                    current_url,
                    headers={"User-Agent": "ResearchGraph/0.1"},
                ) as response:
                    if response.status_code in REDIRECT_STATUSES:
                        if redirect_count >= MAX_REDIRECTS:
                            raise PDFDownloadError("PDF source exceeded the redirect limit.")

                        location = response.headers.get("location")
                        if not location:
                            raise PDFDownloadError("PDF source returned a redirect without a Location header.")

                        next_url = urljoin(current_url, location)
                        validate_public_https_url(next_url)

                        if not _is_allowed_redirect(current_url, next_url):
                            raise PDFDownloadError(
                                "PDF source redirected to an untrusted host."
                            )

                        current_url = next_url
                        continue

                    if response.status_code != 200:
                        raise PDFDownloadError(
                            f"PDF source returned HTTP {response.status_code}."
                        )

                    content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
                    if content_type != "application/pdf":
                        raise PDFDownloadError("Verified source did not return application/pdf.")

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

            raise PDFDownloadError("PDF source exceeded the redirect limit.")

    except PDFDownloadError:
        destination.unlink(missing_ok=True)
        raise
    except httpx.HTTPError as exc:
        destination.unlink(missing_ok=True)
        raise PDFDownloadError("Unable to retrieve the verified PDF source.") from exc
    except Exception:
        destination.unlink(missing_ok=True)
        raise

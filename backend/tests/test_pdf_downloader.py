import socket

import pytest

from app.services.pdf_downloader import (
    PDFDownloadError,
    _is_allowed_redirect,
    validate_public_https_url,
)


def test_downloader_rejects_non_https_urls():
    with pytest.raises(PDFDownloadError, match="HTTPS"):
        validate_public_https_url("http://example.org/paper.pdf")


def test_downloader_rejects_localhost():
    with pytest.raises(PDFDownloadError, match="Local network"):
        validate_public_https_url("https://localhost/paper.pdf")


def test_downloader_rejects_private_dns_resolution(monkeypatch):
    def fake_getaddrinfo(*args, **kwargs):
        return [
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                6,
                "",
                ("10.0.0.8", 443),
            )
        ]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)

    with pytest.raises(PDFDownloadError, match="Private or non-public"):
        validate_public_https_url("https://publisher.example/paper.pdf")


def test_downloader_rejects_credentials_in_url():
    with pytest.raises(PDFDownloadError, match="credentials"):
        validate_public_https_url("https://user:password@publisher.example/paper.pdf")


def test_same_host_redirect_is_allowed():
    assert _is_allowed_redirect(
        "https://publisher.example/old.pdf",
        "https://publisher.example/new.pdf",
    )


def test_mdpi_publisher_to_its_cdn_redirect_is_allowed():
    assert _is_allowed_redirect(
        "https://www.mdpi.com/article.pdf",
        "https://mdpi-res.com/paper.pdf",
    )


def test_unrelated_cross_host_redirect_is_rejected():
    assert not _is_allowed_redirect(
        "https://publisher.example/article.pdf",
        "https://files.example-cdn.com/paper.pdf",
    )


def test_mdpi_redirect_to_unrelated_host_is_rejected():
    assert not _is_allowed_redirect(
        "https://www.mdpi.com/article.pdf",
        "https://untrusted.example/paper.pdf",
    )


def test_lookalike_mdpi_cdn_hostname_is_rejected():
    assert not _is_allowed_redirect(
        "https://www.mdpi.com/article.pdf",
        "https://mdpi-res.com.attacker.example/paper.pdf",
    )

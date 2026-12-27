import pytest

from app.services.license_review import (
    assess_license,
    normalize_license,
)


@pytest.mark.parametrize(
    ("reported", "expected"),
    [
        ("cc-by", "cc-by"),
        ("CC-BY", "cc-by"),
        (
            "https://creativecommons.org/licenses/by/4.0/",
            "by",
        ),
        (
            "https://creativecommons.org/licenses/by-sa/4.0/",
            "by-sa",
        ),
        ("cc0", "cc0"),
        (None, None),
        ("", None),
        ("   ", None),
    ],
)
def test_normalize_license(reported, expected):
    assert normalize_license(reported) == expected


def test_assess_cc_by_license():
    result = assess_license("cc-by")

    assert result.normalized_license == "cc-by"
    assert result.license_name == "CC BY"
    assert result.license_type == "creative_commons"
    assert result.review_required is True


def test_assess_cc0_license():
    result = assess_license("cc0")

    assert result.normalized_license == "cc0"
    assert result.license_name == "CC0"
    assert result.license_type == "public_domain"
    assert result.review_required is True


def test_missing_license_requires_review():
    result = assess_license(None)

    assert result.license_type == "missing"
    assert result.review_required is True


def test_unknown_license_requires_review():
    result = assess_license("some-custom-license")

    assert result.license_type == "unknown"
    assert result.review_required is True


def test_reported_license_is_preserved():
    original = "CC-BY"

    result = assess_license(original)

    assert result.reported_license == original
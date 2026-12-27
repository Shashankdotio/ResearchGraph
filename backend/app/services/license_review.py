
from dataclasses import dataclass


CREATIVE_COMMONS_LICENSES = {
    "cc-by": "CC BY",
    "cc-by-sa": "CC BY-SA",
    "cc-by-nd": "CC BY-ND",
    "cc-by-nc": "CC BY-NC",
    "cc-by-nc-sa": "CC BY-NC-SA",
    "cc-by-nc-nd": "CC BY-NC-ND",
}

PUBLIC_DOMAIN_LICENSES = {
    "cc0": "CC0",
    "public-domain": "Public Domain",
}


@dataclass
class LicenseAssessment:
    reported_license: str | None
    normalized_license: str | None
    license_name: str | None
    license_type: str
    review_required: bool


def normalize_license(license_value: str | None) -> str | None:
    """Normalize a reported license identifier or URL."""

    if license_value is None or not license_value.strip():
        return None

    value = license_value.strip().lower().rstrip("/")

    # Support Creative Commons URLs.
    value = value.replace(
        "https://creativecommons.org/licenses/",
        "",
    )
    value = value.replace(
        "http://creativecommons.org/licenses/",
        "",
    )

    # Remove common version suffixes.
    parts = value.split("/")

    if len(parts) > 1 and parts[-1].replace(".", "").isdigit():
        value = "/".join(parts[:-1])

    # Remove common OpenAlex-style suffixes.
    value = value.removesuffix(".0")

    return value


def assess_license(
    license_value: str | None,
) -> LicenseAssessment:
    """Classify license metadata without granting legal approval."""

    normalized = normalize_license(license_value)

    if normalized is None:
        return LicenseAssessment(
            reported_license=license_value,
            normalized_license=None,
            license_name=None,
            license_type="missing",
            review_required=True,
        )

    if normalized in CREATIVE_COMMONS_LICENSES:
        return LicenseAssessment(
            reported_license=license_value,
            normalized_license=normalized,
            license_name=CREATIVE_COMMONS_LICENSES[normalized],
            license_type="creative_commons",
            review_required=True,
        )

    if normalized in PUBLIC_DOMAIN_LICENSES: 
        return LicenseAssessment(
            reported_license=license_value,
            normalized_license=normalized,
            license_name=PUBLIC_DOMAIN_LICENSES[normalized],
            license_type="public_domain",
            review_required=True,
        )

    return LicenseAssessment(
        reported_license=license_value,
        normalized_license=normalized,
        license_name=None,
        license_type="unknown",
        review_required=True,
    )

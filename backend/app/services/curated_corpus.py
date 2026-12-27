"""Curate a reproducible shortlist from an OpenAlex discovery catalog.

Shortlisting is a relevance decision only. It does not verify source rights
or approve downloading/redistributing any full text.
"""

from copy import deepcopy
from datetime import datetime, timezone
from typing import Any


CURATED_PAPERS: dict[str, dict[str, Any]] = {
    "openalex:W4391011539": {
        "topics": ["transformers_attention", "time_series"],
        "reason": "Applies Transformer attention and temporal pooling to energy time-series signals; reports UK-DALE, REDD, and REFIT datasets.",
        "priority": "high",
    },
    "openalex:W4417024874": {
        "topics": ["transformers_attention", "sequence_models", "time_series"],
        "reason": "Directly compares LSTM, GRU, attention, and Transformer models for time-series prediction using MSE and RMSE.",
        "priority": "medium",
    },
    "openalex:W7134200526": {
        "topics": ["transformers_attention"],
        "reason": "Studies a CNN-Transformer with cross-attention for signal-based fault detection; useful as an applied attention case study.",
        "priority": "medium",
    },
    "openalex:W4316664916": {
        "topics": ["transformers_attention", "time_series"],
        "reason": "Applies a Transformer-based deep learning approach to wind-power forecasting.",
        "priority": "high",
    },
    "openalex:W4404388397": {
        "topics": ["transformers_attention", "time_series"],
        "reason": "Directly studies a Transformer architecture for time-series forecasting and discusses recurrent-model limitations; reported license requires careful review.",
        "priority": "high",
    },
    "openalex:W3181752113": {
        "topics": ["sequence_models"],
        "reason": "Review focused on recurrent sequence-learning architectures and LSTM-versus-GRU comparison.",
        "priority": "high",
    },
    "openalex:W4322631283": {
        "topics": ["sequence_models", "time_series"],
        "reason": "Compares RNN, LSTM, and GRU methods in electrical-load forecasting.",
        "priority": "high",
    },
    "openalex:W7161842667": {
        "topics": ["sequence_models", "time_series"],
        "reason": "Recent comparative study of RNN, LSTM, and GRU for short-term traffic-speed prediction.",
        "priority": "high",
    },
    "openalex:W4380878302": {
        "topics": ["sequence_models", "time_series"],
        "reason": "Compares statistical, recurrent, and hybrid ARIMA-LSTM/GRU approaches for peak electrical-energy consumption.",
        "priority": "high",
    },
    "openalex:W2969111743": {
        "topics": ["sequence_models"],
        "reason": "Explicit LSTM-versus-GRU-versus-bidirectional-RNN sequence-model comparison; application is script generation rather than sensor forecasting.",
        "priority": "medium",
    },
    "openalex:W3022643593": {
        "topics": ["time_series"],
        "reason": "Foundational survey of deep-learning time-series forecasting architectures, encoder-decoder designs, and hybrid models.",
        "priority": "high",
    },
    "openalex:W7160628331": {
        "topics": ["time_series"],
        "reason": "Recent empirical study with thousands of runs across multiple forecasting architectures, synthetic signals, and datasets.",
        "priority": "high",
    },
    "openalex:W4407276595": {
        "topics": ["time_series"],
        "reason": "Recent survey of forecasting architectures, feature extraction, datasets, challenges, and research directions.",
        "priority": "high",
    },
    "openalex:W3107324520": {
        "topics": ["time_series", "sequence_models"],
        "reason": "Large experimental review comparing seven deep-learning architectures across more than 50,000 time series and 12 forecasting problems.",
        "priority": "high",
    },
    "openalex:W4280550128": {
        "topics": ["time_series"],
        "reason": "Detailed tutorial and literature survey covering core deep-forecasting building blocks and research literature.",
        "priority": "high",
    },
    "openalex:W4385484704": {
        "topics": ["wearable_sensors", "time_series"],
        "reason": "Uses wearable-sensor time series for real-world activity recognition in agricultural work.",
        "priority": "high",
    },
    "openalex:W2944563820": {
        "topics": ["wearable_sensors"],
        "reason": "Directly studies machine-learning approaches to human activity recognition from wearable sensor data.",
        "priority": "high",
    },
    "openalex:W2893167122": {
        "topics": ["wearable_sensors"],
        "reason": "Uses wearable sensors to recognize sedentary behavior during daily activities and reports validation results.",
        "priority": "high",
    },
    "openalex:W2893019778": {
        "topics": ["wearable_sensors", "sequence_models"],
        "reason": "Studies sequential human-activity recognition using wearable sensors and a deep temporal model; includes the OPPORTUNITY dataset.",
        "priority": "high",
    },
    "openalex:W4416206457": {
        "topics": ["wearable_sensors"],
        "reason": "Compares traditional machine-learning baselines for wearable-sensor activity recognition using the UCI HAR dataset.",
        "priority": "high",
    },
}

CURATED_CORPUS_SCHEMA_VERSION = 1


def build_curated_corpus(
    discovered_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a 20-paper shortlist, preserving discovery metadata and provenance."""

    records_by_id = {
        record.get("source_id"): record
        for record in discovered_records
        if isinstance(record, dict) and isinstance(record.get("source_id"), str)
    }

    missing_ids = sorted(set(CURATED_PAPERS) - set(records_by_id))
    if missing_ids:
        raise ValueError(
            "Shortlisted papers are missing from the discovery catalog: "
            + ", ".join(missing_ids)
        )

    papers = []
    for source_id, decision in CURATED_PAPERS.items():
        source_record = deepcopy(records_by_id[source_id])
        papers.append(
            {
                **source_record,
                "curation": {
                    "status": "shortlisted",
                    "topics": decision["topics"],
                    "inclusion_reason": decision["reason"],
                    "priority": decision["priority"],
                },
                "source_verification": {
                    "status": "pending",
                    "verified_landing_page_url": None,
                    "verified_pdf_url": None,
                    "verified_license": None,
                    "reviewed_by": None,
                    "reviewed_at": None,
                    "notes": None,
                },
                "rights": {
                    "review_status": "pending",
                    "download_approved": False,
                    "redistribution_approved": False,
                    "reviewed_by": None,
                    "reviewed_at": None,
                    "notes": None,
                },
            }
        )

    payload = {
        "schema_version": CURATED_CORPUS_SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_catalog": "corpus_catalog.json",
        "target_size": len(CURATED_PAPERS),
        "shortlist_note": (
            "Shortlisting reflects topical relevance based on discovery "
            "metadata only. It is not a full-paper quality assessment, "
            "source verification, or rights approval."
        ),
        "papers": papers,
    }
    validate_curated_corpus(payload)
    return payload


def validate_curated_corpus(payload: dict[str, Any]) -> None:
    """Validate IDs, curation metadata, and conservative rights defaults."""

    if not isinstance(payload, dict):
        raise ValueError("Curated corpus must be a JSON object.")
    if payload.get("schema_version") != CURATED_CORPUS_SCHEMA_VERSION:
        raise ValueError("Unsupported curated corpus schema version.")

    papers = payload.get("papers")
    if not isinstance(papers, list):
        raise ValueError("Curated corpus papers must be a list.")

    source_ids = []
    for paper in papers:
        if not isinstance(paper, dict):
            raise ValueError("Each curated paper must be an object.")
        source_id = paper.get("source_id")
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("Each curated paper needs a source_id.")
        source_ids.append(source_id)

        curation = paper.get("curation")
        if not isinstance(curation, dict) or not curation.get("inclusion_reason"):
            raise ValueError(f"Missing curation reason for {source_id}.")

        rights = paper.get("rights")
        if not isinstance(rights, dict):
            raise ValueError(f"Missing rights review for {source_id}.")
        if rights.get("review_status") != "approved" and (
            rights.get("download_approved") is True
            or rights.get("redistribution_approved") is True
        ):
            raise ValueError(
                f"Permissions cannot be granted before rights approval: {source_id}."
            )
        if rights.get("redistribution_approved") is True and (
            rights.get("download_approved") is not True
        ):
            raise ValueError(
                f"Redistribution approval requires download approval: {source_id}."
            )

    if len(source_ids) != len(set(source_ids)):
        raise ValueError("Curated corpus contains duplicate source IDs.")

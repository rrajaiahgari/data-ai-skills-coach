"""PII redaction utilities combining deterministic regex scrubbing and optional Cloud DLP."""

from __future__ import annotations

import os
import re
from typing import Any

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}(?!\d)")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD_RE = re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")
_API_KEY_RE = re.compile(r"\b(?:AIza[0-9A-Za-z\-_]{20,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,})\b")
_EMPLOYEE_ID_RE = re.compile(r"(?i)\b(?:employee[\s_-]?id|badge[\s_-]?no)\s*[:#]?\s*[A-Z0-9]{5,12}\b")

_SENSITIVE_KEY_NAMES = frozenset(
    {
        "email",
        "phone",
        "ssn",
        "credit_card",
        "card_number",
        "api_key",
        "secret",
        "token",
        "password",
        "authorization",
    }
)


class PiiRedactor:
    """Scrubs sensitive PII/secrets from text and nested dictionaries before logging or storage."""

    def __init__(self, use_cloud_dlp: bool | None = None) -> None:
        if use_cloud_dlp is None:
            use_cloud_dlp = os.getenv("ENABLE_CLOUD_DLP", "false").lower() == "true"
        self.use_cloud_dlp = use_cloud_dlp
        self._project_id = os.getenv("GOOGLE_CLOUD_PROJECT")

    def redact_text(self, text: str) -> str:
        """Applies regex scrubbing and optional Google Cloud DLP de-identification."""
        if not text:
            return text

        scrubbed = _API_KEY_RE.sub("[REDACTED_API_KEY]", text)
        scrubbed = _CARD_RE.sub("[REDACTED_CREDIT_CARD]", scrubbed)
        scrubbed = _SSN_RE.sub("[REDACTED_SSN]", scrubbed)
        scrubbed = _EMAIL_RE.sub("[REDACTED_EMAIL]", scrubbed)
        scrubbed = _PHONE_RE.sub("[REDACTED_PHONE]", scrubbed)
        scrubbed = _EMPLOYEE_ID_RE.sub("[REDACTED_EMPLOYEE_ID]", scrubbed)

        if self.use_cloud_dlp and self._project_id:
            scrubbed = self._redact_with_cloud_dlp(scrubbed)
        return scrubbed

    def _redact_with_cloud_dlp(self, text: str) -> str:  # pragma: no cover - requires live GCP DLP
        """Optionally invokes Google Cloud Sensitive Data Protection (DLP) API."""
        try:
            from google.cloud import dlp_v2  # type: ignore[import-untyped]

            client = dlp_v2.DlpServiceClient()
            parent = f"projects/{self._project_id}/locations/global"
            inspect_config = {
                "info_types": [
                    {"name": "EMAIL_ADDRESS"},
                    {"name": "PHONE_NUMBER"},
                    {"name": "CREDIT_CARD_NUMBER"},
                    {"name": "US_SOCIAL_SECURITY_NUMBER"},
                ]
            }
            deidentify_config = {
                "info_type_transformations": {
                    "transformations": [
                        {"primitive_transformation": {"replace_with_info_type_config": {}}}
                    ]
                }
            }
            response = client.deidentify_content(
                request={
                    "parent": parent,
                    "deidentify_config": deidentify_config,
                    "inspect_config": inspect_config,
                    "item": {"value": text},
                }
            )
            return str(response.item.value)
        except Exception:
            return text

    def redact_payload(self, payload: Any) -> Any:
        """Recursively redacts sensitive keys and regex PII patterns inside nested structures."""
        if isinstance(payload, str):
            return self.redact_text(payload)
        if isinstance(payload, dict):
            redacted: dict[str, Any] = {}
            for key, value in payload.items():
                if str(key).lower() in _SENSITIVE_KEY_NAMES:
                    redacted[key] = "[REDACTED_SENSITIVE_FIELD]"
                else:
                    redacted[key] = self.redact_payload(value)
            return redacted
        if isinstance(payload, list):
            return [self.redact_payload(item) for item in payload]
        if isinstance(payload, tuple):
            return tuple(self.redact_payload(item) for item in payload)
        return payload


_DEFAULT_REDACTOR = PiiRedactor()


def redact_text(text: str) -> str:
    """Module-level convenience helper for scrubbing PII from strings."""
    return _DEFAULT_REDACTOR.redact_text(text)


def redact_payload(payload: Any) -> Any:
    """Module-level convenience helper for scrubbing PII from nested structures."""
    return _DEFAULT_REDACTOR.redact_payload(payload)

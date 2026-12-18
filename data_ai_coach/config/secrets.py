"""Secure secret retrieval with Google Cloud Secret Manager and env fallback."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Protocol

logger = logging.getLogger("data_ai_coach.secrets")


class SecretBackend(Protocol):
    """Protocol for secret storage backends."""

    def access_secret(self, secret_id: str, version: str = "latest") -> str | None:
        """Retrieves a secret value by logical ID."""


class SecretProvider:
    """Retrieves runtime credentials from Secret Manager with safe env fallback."""

    def __init__(
        self,
        project_id: str | None = None,
        backend: SecretBackend | None = None,
    ) -> None:
        self.project_id = project_id or os.getenv("GOOGLE_CLOUD_PROJECT")
        self._backend = backend

    def get_secret(
        self,
        secret_id: str,
        env_var: str | None = None,
        version: str = "latest",
    ) -> str | None:
        """Returns a secret from env override, custom backend, or Secret Manager."""
        if env_var:
            env_value = os.getenv(env_var)
            if env_value:
                return env_value

        if self._backend is not None:
            return self._backend.access_secret(secret_id=secret_id, version=version)

        if not self.project_id:
            return None

        try:
            from google.cloud import secretmanager  # type: ignore[import-untyped]

            client = secretmanager.SecretManagerServiceClient()
            name = f"projects/{self.project_id}/secrets/{secret_id}/versions/{version}"
            response = client.access_secret_version(request={"name": name})
            return response.payload.data.decode("utf-8").strip()
        except Exception as exc:  # pragma: no cover - requires live GCP Secret Manager
            logger.warning(
                "Secret Manager lookup skipped or failed; relying on ADC/env.",
                extra={"secret_id": secret_id, "error_type": type(exc).__name__},
            )
            return None


@lru_cache(maxsize=4)
def get_gemini_api_key() -> str | None:
    """Returns the Gemini API key if not running on Vertex AI ADC."""
    provider = SecretProvider()
    secret_id = os.getenv("SECRET_MANAGER_GEMINI_KEY_ID", "gemini-api-key")
    return provider.get_secret(secret_id=secret_id, env_var="GEMINI_API_KEY")

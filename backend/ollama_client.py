"""Optional Ollama server status probe.

Note: Ollama reasoning is NOT used to fabricate threat scores in this phase.
This module checks whether a local Ollama server is reachable and lists models.
"""

from __future__ import annotations

import logging
import httpx

from .schemas import ProviderStatus

logger = logging.getLogger("sentinel.ollama")


def check_ollama_status(base_url: str, configured_model: str = "") -> ProviderStatus:
    """Check if Ollama daemon is reachable without loading heavy models."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        with httpx.Client(timeout=2.0) as client:
            resp = client.get(url)
            resp.raise_for_status()
            payload = resp.json()
            models = [m.get("name", "") for m in payload.get("models", []) if m.get("name")]
            active = configured_model or (models[0] if models else "none_pulled")
            return ProviderStatus(
                available=True,
                model=active,
                device="local_daemon",
                capabilities=["status_probe_only"],
                limitations=[
                    "Ollama semantic reasoning is not integrated into threat classification in this phase."
                ],
            )
    except Exception as exc:
        logger.debug("Ollama not reachable at %s: %s", base_url, exc)
        return ProviderStatus(
            available=False,
            model=configured_model or "not_configured",
            capabilities=[],
            limitations=[
                "Ollama daemon is unreachable or not started.",
                "Ollama semantic reasoning is not integrated into threat classification in this phase.",
            ],
            error=str(exc),
        )

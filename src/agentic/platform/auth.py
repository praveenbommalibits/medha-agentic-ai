"""Security & access control.

Simple API-key auth for the HTTP layer, designed to be replaced: swap
`verify_api_key` for your OIDC/JWT/mTLS dependency and every route stays
unchanged. Keys are supplied via AGENTIC_API_KEYS (comma-separated); an empty
list disables auth for local development and logs a warning.
"""

from __future__ import annotations

import hmac
import logging

from fastapi import Header, HTTPException, status

from agentic.config.settings import settings

logger = logging.getLogger("agentic.auth")
_warned = False


async def verify_api_key(x_api_key: str | None = Header(default=None)) -> str | None:
    global _warned
    valid_keys = settings.api_key_set
    if not valid_keys:
        if not _warned:
            logger.warning("AGENTIC_API_KEYS is empty — HTTP auth is DISABLED (dev mode only).")
            _warned = True
        return None
    if x_api_key and any(hmac.compare_digest(x_api_key, k) for k in valid_keys):
        return x_api_key
    raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing API key")

"""Build-time trust anchors for application updates.

Production releases must set ``GITHUB_REPOSITORY`` and embed at least one
Ed25519 public key.  They deliberately cannot be overridden by environment
variables: changing either value changes who is allowed to publish code.
"""

from types import MappingProxyType
from typing import Mapping


# Format: "owner/repository".  This repository is the authoritative source
# for signed application releases consumed by the updater.
GITHUB_REPOSITORY = "EndBaal/local-ai-transcriber"

# Mapping of stable key IDs to standard-base64 encoded 32-byte Ed25519 public
# keys.  The corresponding private key is local and explicitly ignored by Git.
TRUSTED_UPDATE_KEYS: Mapping[str, str] = MappingProxyType(
    {"local-2026-01": "u8t5bPVB7xUOxbRBCPEwSMB+MW5zaQwZ8PwzhER0yeA="}
)

UPDATE_CHANNEL = "stable"

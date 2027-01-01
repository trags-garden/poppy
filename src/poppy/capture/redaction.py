"""Secret redaction for captured memory content.

Automatic capture can embed a credential verbatim into a memory when the
extraction LLM copies one out of the transcript ("lesson: staging DB is
postgres://admin:hunter2@db"). Sync encryption is local-at-rest only (SQLCipher,
deliberately not end-to-end), so such a memory would reach Trags in
server-readable form unless credentials are redacted before storage.

This deny-list pass masks a handful of high-signal, low-false-positive token
shapes in place and always keeps the memory (masking a token loses far less
than dropping a whole lesson). It is applied at two points, which every capture
path shares:

* to the chat text, before it goes into the extraction prompt. Each turn is masked
  before it is shortened, and ``consolidation.extraction_prompt`` masks the joined
  text again, for a secret that spans two turns;
* to each extracted item, at candidate construction
  (`capture.orchestrator.build_capture_memories`), so every downstream content
  consumer (the reconciler/store and sync) sees only the masked content.

Patterns are anchored and precompiled to keep the per-capture cost negligible.

Patterns: AWS access-key ids, OpenAI ``sk-`` keys, GitHub tokens,
PEM private-key blocks, credentials in connection-string URLs, and bearer tokens.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from poppy.config import PoppyConfig

# The placeholder a masked secret is replaced with. A visible, grep-able marker
# so a reader understands Poppy redacted something (vs. silently dropping it).
MASK = "[REDACTED]"

# Custom redaction is literal-only in v1. Four characters is long enough to
# avoid masking common prose fragments while still covering short credentials.
MIN_CUSTOM_SECRET_LENGTH = 4
_ENV_VAR_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")

PatternReplacement = tuple[re.Pattern[str], str]

# Each entry is (compiled_pattern, replacement). Replacements that keep a capture
# group ("\1...") preserve surrounding structure (the URL, the "Bearer " prefix)
# and mask only the secret; the rest replace the whole matched token.
#
# All patterns are anchored (word boundaries / required prefixes) and require a
# minimum secret length, so ordinary prose and code do not trip them. Order:
# multi-line PEM block first, then structured (URL / bearer), then bare tokens.
_PATTERNS: tuple[PatternReplacement, ...] = (
    # PEM private-key block: mask the whole block (markers + body) — the body is
    # the secret and the markers alone carry no memory value.
    (
        re.compile(
            r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----.*?-----END (?:[A-Z0-9 ]+ )?PRIVATE KEY-----",
            re.DOTALL,
        ),
        MASK,
    ),
    # Credentials in a connection-string URL: keep scheme://user, mask password.
    # e.g. postgres://admin:hunter2@db -> postgres://admin:[REDACTED]@db
    (
        re.compile(r"(://[^:/@\s]+:)([^@/\s]+)(@)"),
        r"\1" + MASK + r"\3",
    ),
    # Bearer token: keep the "Bearer " prefix, mask the token.
    (
        re.compile(r"(\bBearer\s+)([A-Za-z0-9._~+/=-]{16,})", re.IGNORECASE),
        r"\1" + MASK,
    ),
    # AWS access key id (long-term AKIA, temporary ASIA): prefix + 16 uppercase.
    (
        re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
        MASK,
    ),
    # OpenAI-style secret key: sk- (optionally sk-proj-) + a long token body.
    (
        re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}"),
        MASK,
    ),
    # GitHub tokens: PAT (ghp_), OAuth (gho_), user/server/refresh (ghu_/ghs_/ghr_).
    (
        re.compile(r"\bgh[posur]_[A-Za-z0-9]{20,}"),
        MASK,
    ),
)

# A private key that lost one of its markers, because it was pasted over two messages
# or an earlier capture already read the other half. Only lines that look like key
# material next to the marker that is left are masked, so prose around it stays.
# shortcut: in a key pasted over three or more messages, a middle part has no marker
# and is not recognized. Look across messages if that turns out to happen.
_KEY_LINE = r"[A-Za-z0-9+/=]{16,}+(?:\s|\\n)*+"
_KEY_FRAGMENTS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----(?:\s|\\n)*+(?:[A-Za-z-]+: [^\n]*\n\s*)*"
        rf"(?:{_KEY_LINE})+(?:[A-Za-z0-9+/=]{{1,15}}\s*\Z)?"
    ),
    re.compile(
        rf"(?<![A-Za-z0-9+/=])(?:{_KEY_LINE})+(?:[A-Za-z0-9+/=]{{1,15}}(?:\s|\\n)*)?"
        r"-----END (?:[A-Z0-9 ]+ )?PRIVATE KEY-----"
    ),
)


def valid_env_var_name(name: str) -> bool:
    """Return whether ``name`` is a portable shell-style environment name."""
    return bool(_ENV_VAR_NAME.fullmatch(name.strip()))


def load_custom_redaction(config: PoppyConfig) -> tuple[tuple[PatternReplacement, ...], list[str]]:
    """Compile valid custom redaction entries and describe invalid ones.

    Literal entries are escaped before compilation, so user input can never
    become regex syntax. Environment entries resolve their current process
    value each time this loader runs, immediately before capture redaction.
    Missing and short environment values are normal states and stay silent;
    malformed configured entries are reported for ``poppy doctor``.
    """
    patterns: list[PatternReplacement] = []
    issues: list[str] = []

    for position, configured in enumerate(config.redaction_literals, start=1):
        literal = configured.strip()
        if len(literal) < MIN_CUSTOM_SECRET_LENGTH:
            # The literal is itself a secret: identify it by position and length,
            # never by value, so `poppy doctor` output stays safe to share.
            issues.append(
                f"Skipped custom literal #{position} ({len(literal)} characters): "
                f"must be at least {MIN_CUSTOM_SECRET_LENGTH} characters."
            )
            continue
        patterns.append((re.compile(re.escape(literal)), MASK))

    for configured in config.redaction_env_vars:
        name = configured.strip()
        if not valid_env_var_name(name):
            issues.append(f"Skipped environment variable {name!r}: name must be a valid identifier.")
            continue
        value = os.environ.get(name)
        if value is None or len(value) < MIN_CUSTOM_SECRET_LENGTH:
            continue
        patterns.append((re.compile(re.escape(value)), MASK))

    return tuple(patterns), issues


def redact_secrets(text: str, extra_patterns: Sequence[PatternReplacement] = ()) -> str:
    """Mask deny-listed secret token shapes in ``text``, keeping everything else.

    Never raises and never drops content: an input with no secrets is returned
    unchanged (same object).
    """
    if not text:
        return text
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    if "PRIVATE KEY-----" in text:
        for pattern in _KEY_FRAGMENTS:
            text = pattern.sub(MASK, text)
    # Only caller-supplied substitutions are isolated, so one bad pattern
    # cannot block the rest; the built-ins above stay exactly as infallible
    # as before custom redaction existed.
    for pattern, replacement in extra_patterns:
        try:
            text = pattern.sub(replacement, text)
        except Exception:
            continue
    return text


def redactor(config: PoppyConfig) -> Callable[[str], str]:
    """``redact_secrets`` with the built-in patterns and the ones set in ``config``."""
    patterns, _issues = load_custom_redaction(config)
    return lambda text: redact_secrets(text, patterns)

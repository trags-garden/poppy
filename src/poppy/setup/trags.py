"""One-command device-code onboarding for Trags sync.

Flow:
1. Generate an ephemeral RSA key pair for this setup attempt.
2. POST /api/cli-setup/start (anonymous) with the PUBLIC key — get a one-time
   code + setup URL.
3. Open the browser to the setup URL.
4. Poll /api/cli-setup/poll?code=... until the *encrypted* API key arrives.
5. Decrypt it with the private key (which never leaves this process) and store
   it via the standard config-save path, which puts it in the OS keychain when a
   backend is available and otherwise falls back to config.json.

The key is encrypted end-to-end (RSA-OAEP-SHA256). The server never
stores it plaintext and the unauthenticated poll endpoint only ever returns
ciphertext, so a leaked setup code or compromised DB yields nothing usable.
"""

from __future__ import annotations

import base64
import datetime
import math
import sys
import time
import webbrowser

import click
import httpx
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from poppy.config import load_config, parse_setting, update_config
from poppy.runtime import get_poppy_dir
from poppy.sync.choice import SyncChoice, apply_answer, prepare_answer

_DEFAULT_POLL_INTERVAL_S = 2.0
_MAX_POLL_INTERVAL_S = 60.0
_DEFAULT_TIMEOUT_S = 5 * 60
_MAX_SETUP_ATTEMPTS = 3
_MAX_PLAUSIBLE_CODE_LIFETIME_S = 60 * 60
# OAEP-SHA256 padding for a 2048-bit key can wrap up to 190 bytes — far more
# than a usr_* key. The Trags CLI authorization endpoint returns ciphertext
# encrypted with the submitted public key, using these same parameters.
_OAEP = padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()), algorithm=hashes.SHA256(), label=None)


def _generate_device_keypair() -> tuple[rsa.RSAPrivateKey, str]:
    """Return (private_key, public_key_pem) for one device-code attempt."""
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_pem = (
        private_key.public_key()
        .public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        .decode("ascii")
    )
    return private_key, public_pem


def _decrypt_api_key(private_key: rsa.RSAPrivateKey, api_key_encrypted: str) -> str:
    """Decrypt the base64 RSA-OAEP-SHA256 ciphertext returned by /poll."""
    ciphertext = base64.b64decode(api_key_encrypted)
    return private_key.decrypt(ciphertext, _OAEP).decode("utf-8")


def _response_object(response: httpx.Response, phase: str, hint: str = "") -> dict:
    message = f"Malformed Trags setup {phase} response (HTTP {response.status_code}).{hint}"
    try:
        body = response.json()
    except ValueError as exc:
        raise click.ClickException(message) from exc
    if not isinstance(body, dict):
        raise click.ClickException(message)
    return body


def _seconds_until_expiry(expires_at: object) -> float | None:
    """Return the server-reported remaining lifetime, when it is usable."""
    if not isinstance(expires_at, str):
        return None
    try:
        expiry = datetime.datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
        if expiry.tzinfo is None:
            return None
        seconds = (expiry - datetime.datetime.now(datetime.timezone.utc)).total_seconds()
    except (OverflowError, ValueError):
        return None
    # Outside this range the local clock is clearly wrong, so say nothing rather
    # than print a figure that means nothing.
    return seconds if 0 < seconds <= _MAX_PLAUSIBLE_CODE_LIFETIME_S else None


def _valid_for_line(seconds: float) -> str:
    """Describe a code lifetime without implying an already elapsed exact second."""
    if seconds < 60:
        return "This code is valid for less than a minute."
    minutes = math.ceil(seconds / 60)
    unit = "minute" if minutes == 1 else "minutes"
    return f"This code is valid for {minutes} {unit}."


def server_url(poppy_dir, api_url_override: str | None) -> str:
    """The server this setup will connect to."""
    cfg = load_config(poppy_dir)
    try:
        base_url = parse_setting(
            "trags-api-url", api_url_override if api_url_override is not None else cfg.trags_api_url
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    return base_url.rstrip("/")


def run_device_code_flow(api_url_override: str | None = None, *, choice: SyncChoice | None = None) -> None:
    """Walk the device-code flow end-to-end. Prints progress to stdout.

    ``choice`` is the person's answer about what to sync, saved together with
    the key. Without one the machine connects, but uploads wait for the answer.
    """
    poppy_dir = get_poppy_dir()
    base_url = server_url(poppy_dir, api_url_override)

    click.echo(f"Connecting to {base_url}…")

    for attempt in range(1, _MAX_SETUP_ATTEMPTS + 1):
        if _run_device_code_attempt(poppy_dir, base_url, api_url_override, choice):
            return

        # sys.stdin is None when the command starts with stdin closed.
        if sys.stdin is None or not sys.stdin.isatty() or attempt == _MAX_SETUP_ATTEMPTS:
            raise click.ClickException("Setup code expired. Run `poppy setup trags` again.")

        click.echo("\nSetup code expired.")
        click.echo("Press Enter for a new code, or Ctrl-C to stop.")
        sys.stdin.readline()


def _run_device_code_attempt(
    poppy_dir, base_url: str, api_url_override: str | None, choice: SyncChoice | None = None
) -> bool:
    """Run one pairing attempt and return false when its code has expired."""

    # Ephemeral key pair for this attempt. The private key stays in memory and
    # is discarded when the flow ends; only the public key is sent to the server.
    private_key, public_pem = _generate_device_keypair()

    try:
        start = httpx.post(
            f"{base_url}/api/cli-setup/start",
            json={"device_pubkey": public_pem},
            timeout=15.0,
        )
    except httpx.HTTPError as e:
        raise click.ClickException(f"Could not reach Trags at {base_url}: {e}") from e
    if start.status_code != 201:
        raise click.ClickException(f"Failed to start setup (HTTP {start.status_code}): {start.text[:200]}")

    body = _response_object(start, "start")
    if "code" not in body or "setup_url" not in body:
        raise click.ClickException("Malformed Trags setup start response (HTTP 201): missing code or setup_url.")
    poll_interval = body.get("poll_interval_seconds")
    if poll_interval is None or (poll_interval == 0 and not isinstance(poll_interval, bool)):
        poll_interval = _DEFAULT_POLL_INTERVAL_S
    # NaN fails the range check too, and JSON's 1e309 parses as infinity.
    if (
        isinstance(poll_interval, bool)
        or not isinstance(poll_interval, (int, float))
        or not 0 < poll_interval <= _MAX_POLL_INTERVAL_S
    ):
        raise click.ClickException(
            "Malformed Trags setup start response (HTTP 201): poll_interval_seconds must be a number"
            f" above 0 and at most {_MAX_POLL_INTERVAL_S:g}."
        )
    code = body["code"]
    setup_url = body["setup_url"]
    poll_interval = float(poll_interval)
    seconds_until_expiry = _seconds_until_expiry(body.get("expires_at"))

    click.echo("\nOpening your browser to authorize this machine.")
    click.echo(f"  URL:  {setup_url}")
    click.echo(f"  Code: {code}")
    if seconds_until_expiry is not None:
        click.echo(f"  {_valid_for_line(seconds_until_expiry)}")
    click.echo("\nIf the browser doesn't open, paste the URL into it yourself.")
    try:
        webbrowser.open(setup_url)
    except Exception:
        pass  # Best-effort; user has the URL.

    from poppy import telemetry

    device_id = telemetry.get_device_id(poppy_dir)
    poll_params: dict[str, str] = {"code": code}
    if device_id:
        poll_params["device_id"] = device_id

    click.echo("\nWaiting for authorization…")
    # The server decides when a code expires. This deadline is only a backstop,
    # so a local clock running fast cannot end the wait while the code is valid.
    deadline = time.monotonic() + max(_DEFAULT_TIMEOUT_S, seconds_until_expiry or 0.0)
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(poll_interval, remaining))
        try:
            poll = httpx.get(
                f"{base_url}/api/cli-setup/poll",
                params=poll_params,
                timeout=15.0,
            )
        except httpx.HTTPError:
            continue  # Transient network blip; keep polling.

        if poll.status_code == 200:
            # The server consumed the code when it answered 200, so polling again cannot help.
            api_key_encrypted = _response_object(poll, "poll", " Run `poppy setup trags` again.").get(
                "api_key_encrypted"
            )
            if not api_key_encrypted:
                raise click.ClickException("Server returned an empty API key.")
            try:
                api_key = _decrypt_api_key(private_key, api_key_encrypted)
            except Exception as e:  # noqa: BLE001 — surface any decode/decrypt failure cleanly
                raise click.ClickException(
                    "Could not decrypt the API key the server returned. Run `poppy setup trags` again."
                ) from e

            def connect(config):
                # A `config set trags-api-url` that landed mid-pairing would
                # pair this server's key with another server's URL.
                if not api_url_override and config.trags_api_url.rstrip("/") != base_url:
                    raise click.ClickException(
                        "The Trags server URL changed during pairing. Run `poppy setup trags` again."
                    )
                config.set("trags-api-key", api_key)
                if api_url_override:
                    config.set("trags-api-url", base_url)
                if choice is not None:
                    # In the same write as the key, so no sync can run between them.
                    apply_answer(config, base_url, choice)

            if choice is not None:
                prepare_answer(poppy_dir, base_url, choice)
            update_config(poppy_dir, connect)
            from poppy.config import trags_api_key_location

            key_location = trags_api_key_location(poppy_dir)
            if key_location == "keychain":
                click.echo("\n✓ Connected. Your API key is stored in your OS keychain.")
            elif key_location == "config-file":
                # The resolved path, not a literal ~/.poppy: POPPY_DIR moves it.
                click.echo(f"\n✓ Connected. Your API key is saved in {poppy_dir / 'config.json'} (0600).")
            else:
                # keychain-unreadable or none: this session cannot see where the
                # key landed, so name no location rather than assert the file.
                click.echo(
                    "\n✓ Connected. This session could not confirm where the key was stored; "
                    "run `poppy doctor` to check."
                )
            return True

        if poll.status_code == 202:
            continue

        if poll.status_code == 410:
            return False

        if poll.status_code == 404:
            raise click.ClickException(
                "Setup code was not recognized or was already used. Run `poppy setup trags` again."
            )

        raise click.ClickException(f"Unexpected response while polling (HTTP {poll.status_code}): {poll.text[:200]}")

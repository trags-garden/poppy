"""The device-code key pair — keygen + decrypt of the API key.

The PRODUCTION encryptor is the Next.js server (Node `publicEncrypt` with
RSA_PKCS1_OAEP_PADDING + oaepHash 'sha256'), proven to interoperate with this
decrypt path. These unit tests encrypt with the *same* OAEP params in Python so
they run without Node, and guard the Poppy side against parameter drift.
"""

import base64
import datetime
import io

import click
import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding

from poppy.setup.trags import _OAEP, _decrypt_api_key, _generate_device_keypair
from poppy.sync.choice import SyncChoice


class _TerminalInput(io.StringIO):
    """A small stdin double for retry tests that must behave like a terminal."""

    def isatty(self):
        return True


def test_generate_keypair_returns_spki_pem():
    private_key, public_pem = _generate_device_keypair()
    assert public_pem.startswith("-----BEGIN PUBLIC KEY-----")
    assert public_pem.strip().endswith("-----END PUBLIC KEY-----")
    # The PEM round-trips back to a usable public key.
    serialization.load_pem_public_key(public_pem.encode())
    assert private_key.key_size == 2048


def test_encrypt_decrypt_roundtrip():
    private_key, public_pem = _generate_device_keypair()
    pub = serialization.load_pem_public_key(public_pem.encode())
    raw = "usr_abcdefghijklmnopqrstuvwxyz012345"
    # Mirror the server's OAEP-SHA256 params exactly.
    ciphertext = pub.encrypt(
        raw.encode(),
        padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None),
    )
    assert _decrypt_api_key(private_key, base64.b64encode(ciphertext).decode()) == raw


def test_module_oaep_matches_decrypt_path():
    # The shared _OAEP constant is what _decrypt_api_key uses; encrypting with it
    # must round-trip, so a future edit that desyncs the params fails here.
    private_key, public_pem = _generate_device_keypair()
    pub = serialization.load_pem_public_key(public_pem.encode())
    ciphertext = pub.encrypt(b"usr_token", _OAEP)
    assert _decrypt_api_key(private_key, base64.b64encode(ciphertext).decode()) == "usr_token"


def test_decrypt_rejects_garbage():
    private_key, _ = _generate_device_keypair()
    # Not valid base64 / not valid ciphertext — must raise so the setup flow can
    # surface a clean ClickException rather than writing a corrupt key.
    with pytest.raises(Exception):
        _decrypt_api_key(private_key, "this is not base64 ciphertext!!!")


@pytest.mark.parametrize("location", ["config-file", "keychain-unreadable"])
@pytest.mark.parametrize("api_url", [None, "https://example.test", "http://127.0.0.1:8000"])
def test_connected_line_names_the_resolved_config_path(tmp_path, monkeypatch, capsys, location, api_url):
    """The success line names the real config.json, not a literal ~/.poppy.

    And only when the key is actually there: a session that cannot read the
    keychain does not know where the key landed, so it claims no location.
    """
    import httpx

    import poppy.config as config_module
    from poppy import keychain
    from poppy.setup import trags as setup_trags

    monkeypatch.setenv("POPPY_DIR", str(tmp_path))
    # No usable backend, so the key falls back to config.json and the line that
    # names a path is the one under test.
    monkeypatch.setattr(keychain, "available", lambda: False)
    monkeypatch.setattr(setup_trags.webbrowser, "open", lambda *_a, **_k: True)
    if location != "config-file":
        monkeypatch.setattr(config_module, "trags_api_key_location", lambda _poppy_dir: location)

    key = "usr_from_device_flow"
    device_pubkey = {}

    class _Response:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self.text = ""
            self._payload = payload

        def json(self):
            return self._payload

    def fake_post(url, **kwargs):
        if api_url:
            assert url == f"{api_url}/api/cli-setup/start"
        device_pubkey["key"] = serialization.load_pem_public_key(kwargs["json"]["device_pubkey"].encode())
        return _Response(201, {"code": "WXYZ", "setup_url": "https://example.test/cli", "poll_interval_seconds": 0.01})

    def fake_get(url, **kwargs):
        ciphertext = device_pubkey["key"].encrypt(key.encode(), _OAEP)
        return _Response(200, {"api_key_encrypted": base64.b64encode(ciphertext).decode()})

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setattr(httpx, "get", fake_get)

    setup_trags.run_device_code_flow(api_url_override=api_url, choice=SyncChoice(left_out=("client-acme",)))
    saved = config_module.load_config(tmp_path)
    if api_url:
        assert saved.trags_api_url == api_url
    assert saved.sync_choice == {"servers": [saved.trags_api_url], "left_out": ["client-acme"], "no_project": False}

    out = capsys.readouterr().out
    if location == "config-file":
        assert f"Your API key is saved in {tmp_path / 'config.json'} (0600)." in out
    else:
        assert "This session could not confirm where the key was stored" in out
        assert "saved in" not in out
    assert "~/.poppy/config.json" not in out
    assert key not in out


@pytest.mark.parametrize("api_url", ["ftp://nope", "http://attacker.example:8080", ""])
def test_api_url_flag_rejects_unsafe_url_before_network_or_save(tmp_path, monkeypatch, api_url):
    from click.testing import CliRunner

    from poppy.cli.main import cli
    from poppy.setup import trags as setup_trags

    def unexpected_post(*args, **kwargs):
        pytest.fail("invalid URL reached the network")

    monkeypatch.setenv("POPPY_DIR", str(tmp_path))
    monkeypatch.setattr(setup_trags.httpx, "post", unexpected_post)
    result = CliRunner().invoke(cli, ["setup", "trags", "--api-url", api_url])

    assert result.exit_code != 0
    assert result.output.startswith("Error: trags-api-url must use HTTPS")
    assert len(result.output.splitlines()) == 1
    assert not (tmp_path / "config.json").exists()


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(b"not json", id="non-json"),
        pytest.param(b"[]", id="non-object"),
        pytest.param(b'{"setup_url": "https://example.test/cli"}', id="missing-code"),
        pytest.param(b'{"code": "WXYZ"}', id="missing-setup-url"),
        pytest.param(
            b'{"code": "WXYZ", "setup_url": "https://example.test/cli", "poll_interval_seconds": "bad"}',
            id="invalid-interval",
        ),
        pytest.param(
            b'{"code": "WXYZ", "setup_url": "https://example.test/cli", "poll_interval_seconds": -1}',
            id="negative-interval",
        ),
        pytest.param(
            b'{"code": "WXYZ", "setup_url": "https://example.test/cli", "poll_interval_seconds": NaN}',
            id="nan-interval",
        ),
        pytest.param(
            b'{"code": "WXYZ", "setup_url": "https://example.test/cli", "poll_interval_seconds": Infinity}',
            id="infinite-interval",
        ),
        pytest.param(
            b'{"code": "WXYZ", "setup_url": "https://example.test/cli", "poll_interval_seconds": 1e309}',
            id="overflowing-interval",
        ),
        pytest.param(
            b'{"code": "WXYZ", "setup_url": "https://example.test/cli", "poll_interval_seconds": 3600}',
            id="hour-interval",
        ),
        pytest.param(
            b'{"code": "WXYZ", "setup_url": "https://example.test/cli", "poll_interval_seconds": true}',
            id="boolean-interval",
        ),
    ],
)
def test_device_flow_rejects_malformed_start(tmp_path, monkeypatch, content):
    import click
    import httpx

    from poppy.setup import trags as setup_trags

    monkeypatch.setenv("POPPY_DIR", str(tmp_path))
    monkeypatch.setattr(httpx, "post", lambda *_args, **_kwargs: httpx.Response(201, content=content))

    def unexpected_call(*args, **kwargs):
        pytest.fail("Malformed start response must stop before opening a browser or polling")

    monkeypatch.setattr(setup_trags.webbrowser, "open", unexpected_call)
    monkeypatch.setattr(httpx, "get", unexpected_call)
    with pytest.raises(click.ClickException, match="Malformed Trags setup start response") as exc:
        setup_trags.run_device_code_flow()

    assert len(str(exc.value).splitlines()) == 1
    assert not (tmp_path / "config.json").exists()


@pytest.mark.parametrize("content", [pytest.param(b"not json", id="non-json"), pytest.param(b"[]", id="non-object")])
def test_device_flow_rejects_malformed_poll(tmp_path, monkeypatch, content):
    import click
    import httpx

    from poppy.setup import trags as setup_trags

    monkeypatch.setenv("POPPY_DIR", str(tmp_path))
    monkeypatch.setattr(
        httpx,
        "post",
        lambda *_args, **_kwargs: httpx.Response(201, json={"code": "WXYZ", "setup_url": "https://example.test/cli"}),
    )
    monkeypatch.setattr(httpx, "get", lambda *_args, **_kwargs: httpx.Response(200, content=content))
    monkeypatch.setattr(setup_trags.webbrowser, "open", lambda *_args: True)
    monkeypatch.setattr(setup_trags.time, "sleep", lambda *_args: None)

    with pytest.raises(click.ClickException, match="Malformed Trags setup poll response") as exc:
        setup_trags.run_device_code_flow()

    assert str(exc.value).endswith("Run `poppy setup trags` again.")
    assert len(str(exc.value).splitlines()) == 1
    assert not (tmp_path / "config.json").exists()


@pytest.mark.parametrize("interval", [pytest.param(b"null", id="null"), pytest.param(b"0", id="zero")])
def test_device_flow_falls_back_to_default_poll_interval(tmp_path, monkeypatch, interval):
    import click
    import httpx

    from poppy.setup import trags as setup_trags

    monkeypatch.setenv("POPPY_DIR", str(tmp_path))
    content = b'{"code": "WXYZ", "setup_url": "https://example.test/cli", "poll_interval_seconds": ' + interval + b"}"
    monkeypatch.setattr(httpx, "post", lambda *_args, **_kwargs: httpx.Response(201, content=content))
    monkeypatch.setattr(httpx, "get", lambda *_args, **_kwargs: httpx.Response(410))
    monkeypatch.setattr(setup_trags.webbrowser, "open", lambda *_args: True)
    sleeps = []
    monkeypatch.setattr(setup_trags.time, "sleep", sleeps.append)

    with pytest.raises(click.ClickException, match="Setup code expired"):
        setup_trags.run_device_code_flow()

    assert sleeps == [setup_trags._DEFAULT_POLL_INTERVAL_S]


def test_device_flow_shows_server_reported_code_lifetime(tmp_path, monkeypatch, capsys):
    import httpx

    from poppy.setup import trags as setup_trags

    monkeypatch.setenv("POPPY_DIR", str(tmp_path))
    monkeypatch.setattr(
        httpx,
        "post",
        lambda *_args, **_kwargs: httpx.Response(
            201,
            json={
                "code": "WXYZ",
                "setup_url": "https://example.test/cli",
                "expires_at": (datetime.datetime.now(datetime.UTC) + datetime.timedelta(minutes=5)).isoformat(),
            },
        ),
    )
    monkeypatch.setattr(httpx, "get", lambda *_args, **_kwargs: httpx.Response(410))
    monkeypatch.setattr(setup_trags.webbrowser, "open", lambda *_args: True)
    monkeypatch.setattr(setup_trags.time, "sleep", lambda *_args: None)

    with pytest.raises(click.ClickException, match="Setup code expired"):
        setup_trags.run_device_code_flow()

    assert "This code is valid for 5 minutes." in capsys.readouterr().out


@pytest.mark.parametrize("expires_at", [pytest.param(None, id="missing"), pytest.param("not-a-date", id="garbage")])
def test_device_flow_ignores_unusable_expiry_from_older_server(tmp_path, monkeypatch, capsys, expires_at):
    import click
    import httpx

    from poppy.setup import trags as setup_trags

    monkeypatch.setenv("POPPY_DIR", str(tmp_path))
    response = {"code": "WXYZ", "setup_url": "https://example.test/cli"}
    if expires_at is not None:
        response["expires_at"] = expires_at
    monkeypatch.setattr(httpx, "post", lambda *_args, **_kwargs: httpx.Response(201, json=response))
    monkeypatch.setattr(httpx, "get", lambda *_args, **_kwargs: httpx.Response(410))
    monkeypatch.setattr(setup_trags.webbrowser, "open", lambda *_args: True)
    monkeypatch.setattr(setup_trags.time, "sleep", lambda *_args: None)

    with pytest.raises(click.ClickException, match="Setup code expired"):
        setup_trags.run_device_code_flow()

    assert "This code is valid for" not in capsys.readouterr().out


@pytest.mark.parametrize("skew_minutes", [pytest.param(-10, id="clock-fast"), pytest.param(600, id="clock-slow")])
def test_device_flow_keeps_polling_when_local_clock_is_skewed(tmp_path, monkeypatch, capsys, skew_minutes):
    import click
    import httpx

    from poppy.setup import trags as setup_trags

    monkeypatch.setenv("POPPY_DIR", str(tmp_path))
    expires_at = datetime.datetime.now(datetime.UTC) + datetime.timedelta(minutes=skew_minutes)
    response = {"code": "WXYZ", "setup_url": "https://example.test/cli", "expires_at": expires_at.isoformat()}
    polls = []
    monkeypatch.setattr(httpx, "post", lambda *_args, **_kwargs: httpx.Response(201, json=response))
    monkeypatch.setattr(httpx, "get", lambda *_args, **_kwargs: polls.append(1) or httpx.Response(410))
    monkeypatch.setattr(setup_trags.webbrowser, "open", lambda *_args: True)
    monkeypatch.setattr(setup_trags.time, "sleep", lambda *_args: None)

    with pytest.raises(click.ClickException, match="Setup code expired"):
        setup_trags.run_device_code_flow()

    assert polls
    assert "This code is valid for" not in capsys.readouterr().out


def test_device_flow_retries_expired_code_from_terminal(tmp_path, monkeypatch, capsys):
    import httpx

    from poppy import keychain
    from poppy.config import load_config
    from poppy.setup import trags as setup_trags

    monkeypatch.setenv("POPPY_DIR", str(tmp_path))
    monkeypatch.setattr(keychain, "available", lambda: False)
    terminal = _TerminalInput("\n")
    monkeypatch.setattr(setup_trags.sys, "stdin", terminal)
    monkeypatch.setattr(setup_trags.webbrowser, "open", lambda *_args: True)
    monkeypatch.setattr(setup_trags.time, "sleep", lambda *_args: None)
    public_keys = []

    def fake_post(_url, **kwargs):
        public_keys.append(serialization.load_pem_public_key(kwargs["json"]["device_pubkey"].encode()))
        return httpx.Response(201, json={"code": f"CODE{len(public_keys)}", "setup_url": "https://example.test/cli"})

    def fake_get(_url, **_kwargs):
        if len(public_keys) == 1:
            return httpx.Response(410)
        ciphertext = public_keys[-1].encrypt(b"usr_new_code", _OAEP)
        return httpx.Response(200, json={"api_key_encrypted": base64.b64encode(ciphertext).decode()})

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setattr(httpx, "get", fake_get)

    setup_trags.run_device_code_flow()

    assert len(public_keys) == 2
    assert load_config(tmp_path).trags_api_key == "usr_new_code"
    output = capsys.readouterr().out
    assert "Press Enter for a new code, or Ctrl-C to stop." in output
    assert "Code: CODE2" in output


def test_device_flow_expired_code_is_an_error_without_terminal(tmp_path, monkeypatch):
    import httpx
    from click.testing import CliRunner

    from poppy.cli.main import cli
    from poppy.setup import trags as setup_trags

    monkeypatch.setattr(
        httpx,
        "post",
        lambda *_args, **_kwargs: httpx.Response(201, json={"code": "WXYZ", "setup_url": "https://example.test/cli"}),
    )
    monkeypatch.setattr(httpx, "get", lambda *_args, **_kwargs: httpx.Response(410))
    monkeypatch.setattr(setup_trags.webbrowser, "open", lambda *_args: True)
    monkeypatch.setattr(setup_trags.time, "sleep", lambda *_args: None)

    result = CliRunner().invoke(cli, ["setup", "trags"], env={"POPPY_DIR": str(tmp_path)})

    assert result.exit_code == 1
    assert result.output.endswith("Error: Setup code expired. Run `poppy setup trags` again.\n")


def test_device_flow_reports_its_deadline_as_expired(tmp_path, monkeypatch):
    import httpx

    from poppy.setup import trags as setup_trags

    monkeypatch.setenv("POPPY_DIR", str(tmp_path))
    monkeypatch.setattr(
        httpx,
        "post",
        lambda *_args, **_kwargs: httpx.Response(201, json={"code": "WXYZ", "setup_url": "https://example.test/cli"}),
    )
    monkeypatch.setattr(setup_trags, "_DEFAULT_TIMEOUT_S", 0)
    monkeypatch.setattr(setup_trags.webbrowser, "open", lambda *_args: True)
    monkeypatch.setattr(
        httpx,
        "get",
        lambda *_args, **_kwargs: pytest.fail("the client deadline must end before another poll"),
    )

    with pytest.raises(click.ClickException) as excinfo:
        setup_trags.run_device_code_flow()

    assert str(excinfo.value) == "Setup code expired. Run `poppy setup trags` again."


def test_device_flow_stops_after_three_expired_codes(tmp_path, monkeypatch):
    import click
    import httpx

    from poppy.setup import trags as setup_trags

    monkeypatch.setenv("POPPY_DIR", str(tmp_path))
    terminal = _TerminalInput("\n\n")
    monkeypatch.setattr(setup_trags.sys, "stdin", terminal)
    monkeypatch.setattr(setup_trags.webbrowser, "open", lambda *_args: True)
    monkeypatch.setattr(setup_trags.time, "sleep", lambda *_args: None)
    starts = []

    def fake_post(_url, **_kwargs):
        starts.append(None)
        return httpx.Response(201, json={"code": "WXYZ", "setup_url": "https://example.test/cli"})

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setattr(httpx, "get", lambda *_args, **_kwargs: httpx.Response(410))

    with pytest.raises(click.ClickException, match="Setup code expired"):
        setup_trags.run_device_code_flow()

    assert len(starts) == setup_trags._MAX_SETUP_ATTEMPTS


def test_device_flow_reports_unknown_or_used_code_separately(tmp_path, monkeypatch):
    import httpx
    from click.testing import CliRunner

    from poppy.cli.main import cli
    from poppy.setup import trags as setup_trags

    monkeypatch.setattr(
        httpx,
        "post",
        lambda *_args, **_kwargs: httpx.Response(201, json={"code": "WXYZ", "setup_url": "https://example.test/cli"}),
    )
    monkeypatch.setattr(httpx, "get", lambda *_args, **_kwargs: httpx.Response(404))
    monkeypatch.setattr(setup_trags.webbrowser, "open", lambda *_args: True)
    monkeypatch.setattr(setup_trags.time, "sleep", lambda *_args: None)

    result = CliRunner().invoke(cli, ["setup", "trags"], env={"POPPY_DIR": str(tmp_path)})

    assert result.exit_code == 1
    assert "Setup code was not recognized or was already used." in result.output
    assert "Setup code expired." not in result.output


@pytest.mark.parametrize(
    ("old_host_state", "override", "expected"),
    [
        pytest.param(False, None, "https://api.trags.ai", id="fresh-install"),
        pytest.param(True, None, "https://trags.ai", id="synced-with-old-host"),
        pytest.param(True, "https://self-hosted.example/", "https://self-hosted.example", id="override-wins"),
    ],
)
def test_device_flow_host(tmp_path, monkeypatch, old_host_state, override, expected):
    import json

    import click
    import httpx

    from poppy.setup import trags as setup_trags

    monkeypatch.setenv("POPPY_DIR", str(tmp_path))
    if old_host_state:
        (tmp_path / "sync_state.json").write_text(json.dumps({"remotes": {"https://trags.ai": {}}}))
    posted = []

    def fake_post(url, **_kwargs):
        posted.append(url)
        return httpx.Response(410)

    monkeypatch.setattr(httpx, "post", fake_post)
    with pytest.raises(click.ClickException, match="Failed to start setup"):
        setup_trags.run_device_code_flow(override)

    assert posted == [f"{expected}/api/cli-setup/start"]


def test_device_flow_refuses_key_when_url_changed_mid_pairing(tmp_path, monkeypatch, capsys):
    """A URL switched by another process during pairing never gets this server's key."""
    import json

    import click
    import httpx

    from poppy import keychain
    from poppy.config import load_config
    from poppy.setup import trags as setup_trags

    monkeypatch.setenv("POPPY_DIR", str(tmp_path))
    monkeypatch.setattr(keychain, "available", lambda: False)
    monkeypatch.setattr(setup_trags.webbrowser, "open", lambda *_a, **_k: True)
    monkeypatch.setattr(setup_trags.time, "sleep", lambda *_a: None)
    (tmp_path / "config.json").write_text(json.dumps({"trags_api_url": "https://server-a.example"}))

    key = "usr_issued_by_server_a"
    device_pubkey = {}

    def fake_post(url, **kwargs):
        assert url == "https://server-a.example/api/cli-setup/start"
        device_pubkey["key"] = serialization.load_pem_public_key(kwargs["json"]["device_pubkey"].encode())
        return httpx.Response(201, json={"code": "WXYZ", "setup_url": "https://server-a.example/cli"})

    def fake_get(url, **_kwargs):
        # Another process runs `poppy config set trags-api-url` while the browser step is open.
        (tmp_path / "config.json").write_text(json.dumps({"trags_api_url": "https://server-b.example"}))
        ciphertext = device_pubkey["key"].encrypt(key.encode(), _OAEP)
        return httpx.Response(200, json={"api_key_encrypted": base64.b64encode(ciphertext).decode()})

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setattr(httpx, "get", fake_get)

    with pytest.raises(click.ClickException, match="server URL changed during pairing") as excinfo:
        setup_trags.run_device_code_flow()

    assert excinfo.value.exit_code != 0
    cfg = load_config(tmp_path)
    assert cfg.trags_api_url == "https://server-b.example"
    assert cfg.trags_api_key is None
    assert key not in (tmp_path / "config.json").read_text()
    assert "Connected" not in capsys.readouterr().out

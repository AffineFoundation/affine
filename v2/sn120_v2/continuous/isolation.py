"""Hard local/production separation. Every test machine read uses ReadOnlyStore."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping

from ..errors import ConfigError


class ReadOnlyStore:
    def __init__(self, store):
        self._store = store

    def get(self, key): return self._store.get(key)
    def get_file(self, key, path): return self._store.get_file(key, path)
    def exists(self, key): return self._store.exists(key)
    def size(self, key): return self._store.size(key)
    def sha256(self, key): return self._store.sha256(key)
    def list(self, prefix): return self._store.list(prefix)

    @staticmethod
    def _refuse(*args, **kwargs):
        raise ConfigError("continuous evaluation cannot write a production object store")

    put = put_file = copy = delete = _refuse


FORBIDDEN_ENV = (
    "BT_WALLET_NAME", "BT_WALLET_HOTKEY", "BT_WALLET_PATH", "BT_WALLET_COLDKEY",
    "BITTENSOR_WALLET", "WALLET_NAME", "WALLET_HOTKEY", "WALLET_PATH",
    "MNEMONIC", "SEED_PHRASE", "PRIVATE_KEY", "COLDKEY_PRIVATE_KEY",
)


def assert_no_wallet(environ: Mapping[str, str] | None = None) -> None:
    """Refuse any configured chain-signing identity before opening a store."""
    environ = os.environ if environ is None else environ
    names = [name for name in FORBIDDEN_ENV if environ.get(name)]
    # Do not print the value of a forbidden variable: only its name.
    for name, value in environ.items():
        upper = name.upper()
        if value and (upper.endswith("_MNEMONIC") or upper.endswith("_PRIVATE_KEY")) and name not in names:
            names.append(name)
    if names:
        raise ConfigError("wallet/signing configuration is forbidden: " + ", ".join(sorted(names)))
    home = Path(environ.get("HOME", str(Path.home())))
    if (home / ".bittensor" / "wallets").exists():
        raise ConfigError("a wallet directory is configured on this machine; run only in an isolated account")

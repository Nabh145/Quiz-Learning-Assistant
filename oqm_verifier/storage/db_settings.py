"""Editable database configuration used by :mod:`database`."""

from typing import Any


# Change these values here for the local database setup. Keep credentials local
# and out of version control if this file is ever shared.
DATABASE_SETTINGS: dict[str, Any] = {
    "drivername": "postgresql+psycopg",
    "username": None,
    "password": None,
    "host": "127.0.0.1",
    "port": 5432,
    "database": "oqm_verifier",
    "connect_timeout": 5,
    "pool_pre_ping": True,
    "echo": False,
}

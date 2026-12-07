from pathlib import Path

import duckdb
from duckdb import DuckDBPyConnection

DB_CONFIG = {
    "threads": 1,
    "memory_limit": "512MB",
    "autoload_known_extensions": "false",
    "autoinstall_known_extensions": "false",
}
READONLY_CONFIG = {
    **DB_CONFIG,
    "memory_limit": "256MB",
    "enable_external_access": "false",
    "lock_configuration": "true",
    "python_enable_replacements": "false",
    "max_temp_directory_size": "0B",
}


def open_readonly_database(path: Path) -> DuckDBPyConnection:
    return duckdb.connect(str(path), read_only=True, config=READONLY_CONFIG)

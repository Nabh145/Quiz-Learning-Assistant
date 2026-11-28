"""Connect to the verifier database and initialize its tables on demand."""

import logging

from sqlalchemy import URL, create_engine, inspect, make_url, text
from sqlalchemy.orm import sessionmaker

from oqm_verifier.storage.db_models import Base
from oqm_verifier.storage.db_settings import DATABASE_SETTINGS

logger = logging.getLogger(__name__)


class Database:
    def __init__(
        self,
        url: str | URL | None = None,
        *,
        settings: dict[str, object] | None = None,
    ) -> None:
        """Create the engine from editable settings, with an optional URL override."""
        if url is not None and settings is not None:
            raise ValueError("Pass either url or settings, not both.")

        resolved_settings = settings if settings is not None else DATABASE_SETTINGS
        database_url = make_url(url) if isinstance(url, str) else url
        if database_url is None:
            database_url = URL.create(
                drivername=str(resolved_settings["drivername"]),
                username=resolved_settings.get("username"),
                password=resolved_settings.get("password"),
                host=resolved_settings.get("host"),
                port=resolved_settings.get("port"),
                database=resolved_settings.get("database"),
            )
        engine_options: dict[str, object] = {
            "pool_pre_ping": bool(resolved_settings.get("pool_pre_ping", True)),
            "echo": bool(resolved_settings.get("echo", False)),
        }
        if database_url.drivername.startswith("postgresql"):
            engine_options["connect_args"] = {
                "connect_timeout": int(resolved_settings.get("connect_timeout", 5))
            }

        self.engine = create_engine(database_url, **engine_options)
        self.session = sessionmaker(bind=self.engine)

    def initialize_schema(self) -> list[str]:
        """Create missing tables in the existing database."""
        logger.info("Checking database connection and pgvector extension")
        with self.engine.begin() as connection:
            # The vector extension must exist before PostgreSQL sees vector columns.
            extension_enabled = connection.scalar(
                text("SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')")
            )
            if not extension_enabled:
                raise RuntimeError("Enable the vector extension in the verifier database first.")

            # create_all initializes missing tables. Schema changes need a migration.
            Base.metadata.create_all(connection)
            inspector = inspect(connection)
            tables = [
                table.name
                for table in Base.metadata.sorted_tables
                if inspector.has_table(table.name, schema=table.schema)
            ]
            logger.info("Database schema initialized: tables=%s", ",".join(tables))
            return tables

    def close(self) -> None:
        self.engine.dispose()


if __name__ == "__main__":
    database = Database()
    try:
        tables = database.initialize_schema()
        print("Verifier tables ready:", ", ".join(tables))
    finally:
        database.close()

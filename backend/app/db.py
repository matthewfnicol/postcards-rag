import os
from collections.abc import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from sqlalchemy.engine import make_url

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg://postgres:postgres@localhost:5432/postcards_rag",
)

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


def ensure_database_exists() -> None:
    url = make_url(DATABASE_URL)
    target_db = url.database
    if not target_db:
        return

    # Connect to the built-in 'postgres' maintenance database to check/create target_db
    admin_url = url.set(database="postgres")
    admin_engine = create_engine(admin_url, isolation_level="AUTOCOMMIT")

    try:
        with admin_engine.connect() as conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :name"),
                {"name": target_db},
            ).scalar()

            if not exists:
                # Quote identifier safely in case of hyphens/uppercase
                safe_db_name = target_db.replace('"', '""')
                conn.execute(text(f'CREATE DATABASE "{safe_db_name}"'))
                print(f"Created database: {target_db}")
    finally:
        admin_engine.dispose()

def init_db() -> None:
    ensure_database_exists()

    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))

    Base.metadata.create_all(bind=engine)

def get_db() -> Generator[Session, None, None]:
    db = SessionLocal() # Created at start of HTTP request shared across all dependencies in the request.
    try:
        yield db
    finally:
        db.close()

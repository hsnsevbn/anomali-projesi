"""Veritabani baglanti konfigurasyonu (PostgreSQL 16 - Docker)."""

import os
from sqlalchemy import create_engine


DB_HOST = os.getenv("PGHOST", "localhost")
DB_PORT = int(os.getenv("PGPORT", "5432"))
DB_USER = os.getenv("PGUSER", "postgres")
DB_PASSWORD = os.getenv("PGPASSWORD", "123456")
DB_NAME = os.getenv("PGDATABASE", "anomaly_db")


def get_database_url() -> str:
    """SQLAlchemy + psycopg2 baglanti adresini dondurur."""
    return (
        f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}"
        f"@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    )


def get_engine():
    """PostgreSQL icin SQLAlchemy Engine olusturur."""
    return create_engine(get_database_url(), pool_pre_ping=True)

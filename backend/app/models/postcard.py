from app.db import Base
from pgvector.sqlalchemy import Vector
from sqlalchemy import Index, Integer, String, Text
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

EMBEDDING_DIM = 768  # google/siglip-base-patch16-384 output size


class Postcard(Base):
    __tablename__ = "postcards"

    item_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    image_path: Mapped[str] = mapped_column(Text, nullable=False)
    source_url: Mapped[str] = mapped_column(Text, nullable=False)

    # Normalized spatio-temporal columns (shared pattern for future news correlation)
    state: Mapped[str | None] = mapped_column(String(64), index=True)
    city: Mapped[str | None] = mapped_column(String(128), index=True)
    year: Mapped[int | None] = mapped_column(Integer, index=True)
    decade: Mapped[int | None] = mapped_column(Integer, index=True)
    date_raw: Mapped[str | None] = mapped_column(String(64))

    subjects: Mapped[list[str]] = mapped_column(ARRAY(String), default=list)
    description: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list)

    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM), nullable=False)

    __table_args__ = (
        Index("ix_postcards_state_year", "state", "year"),
        Index("ix_postcards_state_decade", "state", "decade"),
    )

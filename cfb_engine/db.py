from sqlalchemy import (
    create_engine, String, Float, DateTime, JSON, ForeignKey,
    UniqueConstraint, Index, CheckConstraint
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from datetime import datetime

class Base(DeclarativeBase):
    pass

class RawPayload(Base):
    __tablename__ = "raw_payloads"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    sha256: Mapped[str] = mapped_column(String, unique=True, nullable=False)
    source: Mapped[str] = mapped_column(String, nullable=False)
    league: Mapped[str] = mapped_column(String, nullable=False)
    received_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=datetime.utcnow)
    origin_url: Mapped[str | None] = mapped_column(String, nullable=True)
    content: Mapped[dict] = mapped_column(JSON, nullable=False)
    __table_args__ = (
        CheckConstraint("source in ('pick6_net','pick6_dom','cfbd','sportsline','manual')"),
        CheckConstraint("league in ('cfb','nfl','nba','mlb','nhl','custom')"),
    )

class Offer(Base):
    __tablename__ = "offers"
    offer_id: Mapped[str] = mapped_column(String, primary_key=True)
    raw_id: Mapped[str] = mapped_column(String, ForeignKey("raw_payloads.id", ondelete="CASCADE"), nullable=False)
    league: Mapped[str] = mapped_column(String, nullable=False)
    market: Mapped[str] = mapped_column(String, nullable=False)
    stat_name: Mapped[str] = mapped_column(String, nullable=False)
    player_id: Mapped[str | None] = mapped_column(String)
    player_name: Mapped[str] = mapped_column(String, nullable=False)
    team: Mapped[str | None] = mapped_column(String)
    opponent: Mapped[str | None] = mapped_column(String)
    threshold: Mapped[float] = mapped_column(Float, nullable=False)
    line_type: Mapped[str] = mapped_column(String, nullable=False, default="more_less")
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=datetime.utcnow)
    __table_args__ = (
        UniqueConstraint("offer_id","league","market","threshold", name="uq_offer_line"),
        Index("ix_offers_lmk_created", "league","market","created_at"),
    )

def init_db(db_url: str):
    eng = create_engine(db_url, future=True)
    Base.metadata.create_all(eng)
    return eng
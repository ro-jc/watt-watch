import os
from datetime import datetime
from zoneinfo import ZoneInfo
from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field
from db import init_db, insert_reading

API_KEY = os.getenv("METER_API_KEY")
DEFAULT_TZ = ZoneInfo(os.getenv("METER_TIMEZONE", "Asia/Kolkata"))

app = FastAPI(title="Meter Ingestion API")


@app.on_event("startup")
def on_startup():
    init_db()


def verify_api_key(x_api_key: str | None = Header(default=None)):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")


class ReadingIn(BaseModel):
    reading: float = Field(..., gt=0, description="Meter reading in kWh")
    timestamp: str | None = Field(default=None, description="ISO-8601 timestamp; defaults to now")
    state: str | None = Field(default=None, pattern="^(Leave|Enter)$")
    image_file: str | None = Field(default=None, description="Optional legacy crop filename")
    source: str = Field(default="siri")


@app.post("/api/v1/readings", status_code=status.HTTP_201_CREATED, dependencies=[Depends(verify_api_key)])
def create_reading(payload: ReadingIn):
    if payload.timestamp:
        try:
            dt = datetime.fromisoformat(payload.timestamp)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid ISO timestamp")
    else:
        dt = datetime.now(DEFAULT_TZ)

    # Normalize to naive local ISO string if app.py compares naive timestamps on slider/resample
    normalized_ts = dt.replace(tzinfo=None).isoformat() if dt.tzinfo else dt.isoformat()

    try:
        row_id = insert_reading(
            reading=payload.reading,
            timestamp_iso=normalized_ts,
            state=payload.state,
            image_file=payload.image_file,
            source=payload.source,
        )
    except Exception as exc:
        if "UNIQUE constraint failed" in str(exc):
            raise HTTPException(status_code=409, detail="Reading for this timestamp already exists")
        raise HTTPException(status_code=500, detail=str(exc))

    return {"id": row_id, "timestamp": normalized_ts, "reading": payload.reading}

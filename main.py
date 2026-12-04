"""FastAPI web server for My Taste Map recommendation service."""

from __future__ import annotations

import asyncio
from contextlib import aclosing, asynccontextmanager
import json
from pathlib import Path
import time
from typing import Any
import uuid

from dotenv import load_dotenv
from fastapi import FastAPI, status
from fastapi.responses import FileResponse, JSONResponse
from google.adk.events import Event
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from pydantic import BaseModel

# Load environment variables from taste_matcher/.env without logging keys
BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / "taste_matcher" / ".env"
SPOTS_PATH = BASE_DIR / "taste_matcher" / "jeju_spots.json"
load_dotenv(dotenv_path=ENV_PATH)

from taste_matcher.agent import root_agent
from taste_matcher.tools import build_maps_link

APP_NAME = "taste_matcher"
session_service = InMemorySessionService()
runner = Runner(
    app_name=APP_NAME,
    agent=root_agent,
    session_service=session_service,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    await runner.close()


app = FastAPI(title="My Taste Map", lifespan=lifespan)


class RecommendRequest(BaseModel):
    query: str = ""


@app.get("/")
async def serve_index():
    """Serves the static index.html UI."""
    index_path = BASE_DIR / "static" / "index.html"
    return FileResponse(index_path)


@app.get("/api/spots")
async def list_spots():
    """Returns curated Jeju spots with Google Maps links."""
    try:
        with open(SPOTS_PATH, mode="r", encoding="utf-8") as f:
            raw_spots: list[dict[str, Any]] = json.load(f)
    except Exception:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"status": "error", "spots": []},
        )

    spots_with_links: list[dict[str, Any]] = []
    for spot in raw_spots:
        spot_copy = dict(spot)
        spot_id = str(spot_copy.get("id", ""))
        link_info = build_maps_link(spot_id)
        spot_copy["maps_url"] = (
            link_info.get("maps_url", "") if link_info.get("status") == "ok" else ""
        )
        spots_with_links.append(spot_copy)

    return {"status": "ok", "spots": spots_with_links}


@app.post("/api/recommend")
async def recommend(payload: RecommendRequest):
    """Processes recommendation requests and returns structured responses."""
    started_at = time.perf_counter()
    raw_query = payload.query if payload.query is not None else ""
    cleaned_query = raw_query.strip()

    if not cleaned_query:
        elapsed = round(time.perf_counter() - started_at, 2)
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "status": "error",
                "reply_text": "Please enter a place name, Google Maps link, or a short description.",
                "low_match": None,
                "spots": [],
                "elapsed_seconds": elapsed,
            },
        )

    if len(cleaned_query) > 500:
        elapsed = round(time.perf_counter() - started_at, 2)
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "status": "error",
                "reply_text": "Your input is too long. Please keep it within 500 characters.",
                "low_match": None,
                "spots": [],
                "elapsed_seconds": elapsed,
            },
        )

    user_id = str(uuid.uuid4())
    session_id = str(uuid.uuid4())
    abort_signal = asyncio.Event()

    await session_service.create_session(
        app_name=APP_NAME,
        user_id=user_id,
        session_id=session_id,
    )

    last_search_result: dict[str, Any] | None = None
    reply_text_parts: list[str] = []

    async def _execute_agent():
        nonlocal last_search_result
        new_message = types.Content(
            role="user",
            parts=[types.Part.from_text(text=cleaned_query)],
        )

        async with aclosing(
            runner.run_async(
                user_id=user_id,
                session_id=session_id,
                new_message=new_message,
                abort_signal=abort_signal,
            )
        ) as event_stream:
            async for event in event_stream:
                if not isinstance(event, Event):
                    continue

                # Collect function tool responses (if search_jeju_spots was called)
                for fr in event.get_function_responses():
                    if fr.name == "search_jeju_spots" and isinstance(fr.response, dict):
                        last_search_result = fr.response

                # Collect final reply text
                if event.is_final_response() and event.content and event.content.parts:
                    for part in event.content.parts:
                        # Exclude internal thought parts if any
                        if getattr(part, "thought", False):
                            continue
                        if part.text:
                            reply_text_parts.append(part.text)

    try:
        await asyncio.wait_for(_execute_agent(), timeout=40.0)
    except asyncio.TimeoutError:
        abort_signal.set()
        elapsed = round(time.perf_counter() - started_at, 2)
        return JSONResponse(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            content={
                "status": "error",
                "reply_text": "The request timed out after 40 seconds. Please try again.",
                "low_match": None,
                "spots": [],
                "elapsed_seconds": elapsed,
            },
        )
    except Exception:
        abort_signal.set()
        elapsed = round(time.perf_counter() - started_at, 2)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "status": "error",
                "reply_text": "An internal error occurred while processing your request. Please try again.",
                "low_match": None,
                "spots": [],
                "elapsed_seconds": elapsed,
            },
        )
    finally:
        # Guarantee session deletion to keep memory clean without storing user conversations
        try:
            await session_service.delete_session(
                app_name=APP_NAME,
                user_id=user_id,
                session_id=session_id,
            )
        except Exception:
            pass

    # Build response payload
    reply_text = "\n".join(reply_text_parts).strip()
    if not reply_text:
        reply_text = "No recommendation response was generated. Please try again."

    low_match: bool | None = None
    spots_list: list[dict[str, Any]] = []

    if last_search_result is not None:
        low_match = last_search_result.get("low_match", None)
        raw_spots = last_search_result.get("spots", [])

        for s in raw_spots:
            spot_id = str(s.get("id", ""))
            link_info = build_maps_link(spot_id)
            maps_url = link_info.get("maps_url", "") if link_info.get("status") == "ok" else ""

            spots_list.append(
                {
                    "id": spot_id,
                    "name_ko": s.get("name_ko", ""),
                    "name_en": s.get("name_en", ""),
                    "category": s.get("category", ""),
                    "area": s.get("area", ""),
                    "curator_rating": s.get("curator_rating", 0.0),
                    "curator_note": s.get("curator_note", ""),
                    "visited_at": s.get("visited_at", ""),
                    "mood_tags": s.get("mood_tags", []),
                    "purpose_tags": s.get("purpose_tags", []),
                    "access_tags": s.get("access_tags", []),
                    "matched_tags": s.get("matched_tags", []),
                    "match_count": s.get("match_count", 0),
                    "maps_url": maps_url,
                }
            )

    elapsed = round(time.perf_counter() - started_at, 2)
    return {
        "status": "ok",
        "reply_text": reply_text,
        "low_match": low_match,
        "spots": spots_list,
        "elapsed_seconds": elapsed,
    }

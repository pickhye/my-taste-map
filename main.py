"""FastAPI web server for My Taste Map recommendation service."""

from __future__ import annotations

import asyncio
from contextlib import aclosing, asynccontextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any
import urllib.parse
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
from taste_matcher.maps_list import ListUnreadable, resolve_saved_list
from taste_matcher.tools import build_maps_link
from taste_matcher.web_scout import web_scout_agent

APP_NAME = "taste_matcher"
session_service = InMemorySessionService()

runner = Runner(
    app_name=APP_NAME,
    agent=root_agent,
    session_service=session_service,
)

web_scout_runner = Runner(
    app_name=APP_NAME,
    agent=web_scout_agent,
    session_service=session_service,
)

# Daily in-memory rate limiter for web search
_daily_lock = threading.Lock()
_daily_counter_date: str = ""
_daily_counter: int = 0

VALID_CATEGORIES: frozenset[str] = frozenset({"cafe", "restaurant", "walk", "food", "all"})
VALID_MOODS: frozenset[str] = frozenset({"quiet", "cozy", "lively", "scenic"})
VALID_PURPOSES: frozenset[str] = frozenset(
    {"work_study", "solo_dining", "walking", "chatting"}
)
ALLOWED_LANGS: dict[str, str] = {
    "en": "English",
    "zh": "Simplified Chinese",
    "ko": "Korean",
}


def _resolve_lang(lang: str | None) -> tuple[str, str]:
    """Resolves a requested language code to (code, language_name), defaulting to English."""
    if isinstance(lang, str):
        code = lang.strip().lower()
        if code in ALLOWED_LANGS:
            return code, ALLOWED_LANGS[code]
    return "en", ALLOWED_LANGS["en"]


def _check_and_increment_daily_cap() -> bool:
    """Checks whether the web search daily cap has been reached and increments if allowed."""
    global _daily_counter_date, _daily_counter
    today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    cap_str = os.getenv("WEB_DAILY_CAP", "60")
    try:
        cap_val = int(cap_str)
    except ValueError:
        cap_val = 60

    with _daily_lock:
        if _daily_counter_date != today_utc:
            _daily_counter_date = today_utc
            _daily_counter = 0
        if _daily_counter >= cap_val:
            return False
        _daily_counter += 1
        return True


def _extract_grounding_info(events: list[Event]) -> tuple[list[dict[str, str]], str | None]:
    """Extracts sources and search suggestion rendered HTML from events."""
    sources: list[dict[str, str]] = []
    seen_uris: set[str] = set()
    search_suggestions_html: str | None = None

    for event in events:
        gm = getattr(event, "grounding_metadata", None)
        if not gm:
            continue

        if search_suggestions_html is None:
            sep = getattr(gm, "search_entry_point", None)
            if isinstance(sep, dict):
                rc = sep.get("rendered_content")
            else:
                rc = getattr(sep, "rendered_content", None)
            if rc and isinstance(rc, str) and rc.strip():
                search_suggestions_html = rc.strip()

        chunks = getattr(gm, "grounding_chunks", None)
        if isinstance(gm, dict):
            chunks = gm.get("grounding_chunks")
        if chunks and isinstance(chunks, list):
            for chunk in chunks:
                title = ""
                uri = ""
                if isinstance(chunk, dict):
                    web = chunk.get("web")
                    if isinstance(web, dict):
                        title = web.get("title", "") or ""
                        uri = web.get("uri", "") or ""
                    else:
                        title = chunk.get("title", "") or ""
                        uri = chunk.get("uri", "") or ""
                else:
                    web = getattr(chunk, "web", None)
                    if web:
                        title = getattr(web, "title", "") or ""
                        uri = getattr(web, "uri", "") or ""
                    else:
                        title = getattr(chunk, "title", "") or ""
                        uri = getattr(chunk, "uri", "") or ""

                title_str = str(title).strip()
                uri_str = str(uri).strip()
                if uri_str and uri_str not in seen_uris:
                    seen_uris.add(uri_str)
                    sources.append({"title": title_str or uri_str, "uri": uri_str})

    return sources, search_suggestions_html


def _parse_web_scout_picks(raw_text: str) -> list[dict[str, Any]]:
    """Parses JSON text output from web_scout_agent into pick structures."""
    if not raw_text or not raw_text.strip():
        return []
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    try:
        data = json.loads(cleaned)
    except Exception:
        return []

    if not isinstance(data, dict):
        return []

    raw_picks = data.get("picks")
    if not isinstance(raw_picks, list):
        return []

    valid_picks: list[dict[str, Any]] = []
    for item in raw_picks[:3]:
        if not isinstance(item, dict):
            continue
        name_en = item.get("name_en")
        if not name_en or not isinstance(name_en, str) or not name_en.strip():
            continue

        name_en_str = name_en.strip()
        name_ko = item.get("name_ko")
        name_ko_str = (
            name_ko.strip()
            if (isinstance(name_ko, str) and name_ko.strip())
            else None
        )

        area = str(item.get("area") or "").strip()
        why = str(item.get("why") or "").strip()[:300]

        name_target = name_ko_str or name_en_str
        encoded_query = urllib.parse.quote_plus(f"{name_target} Jeju")
        maps_url = (
            f"https://www.google.com/maps/search/?api=1&query={encoded_query}"
        )

        valid_picks.append(
            {
                "name_en": name_en_str,
                "name_ko": name_ko_str,
                "area": area,
                "why": why,
                "maps_url": maps_url,
            }
        )

    return valid_picks


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    await runner.close()
    await web_scout_runner.close()


app = FastAPI(title="My Taste Map", lifespan=lifespan)


class RecommendRequest(BaseModel):
    query: str = ""
    places: list[str] | None = None
    lang: str | None = None


class WebPicksProfile(BaseModel):
    category: Any = None
    mood_tags: Any = None
    purpose_tags: Any = None


class WebPicksRequest(BaseModel):
    profile: WebPicksProfile | None = None
    lang: str | None = None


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

    if payload.places is not None:
        cleaned_places = [p.strip() for p in payload.places if isinstance(p, str) and p.strip()]
        if not cleaned_places:
            elapsed = round(time.perf_counter() - started_at, 2)
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={
                    "status": "error",
                    "reply_text": "Please enter at least one place name, Google Maps link, or a short description.",
                    "low_match": None,
                    "spots": [],
                    "elapsed_seconds": elapsed,
                },
            )
        if len(cleaned_places) > 3:
            elapsed = round(time.perf_counter() - started_at, 2)
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={
                    "status": "error",
                    "reply_text": "You can enter up to 3 places at a time.",
                    "low_match": None,
                    "spots": [],
                    "elapsed_seconds": elapsed,
                },
            )
        for p in cleaned_places:
            is_url = p.startswith("http://") or p.startswith("https://")
            if is_url and len(p) > 600:
                elapsed = round(time.perf_counter() - started_at, 2)
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={
                        "status": "error",
                        "reply_text": "Links must be within 600 characters.",
                        "low_match": None,
                        "spots": [],
                        "elapsed_seconds": elapsed,
                    },
                )
            elif not is_url and len(p) > 200:
                elapsed = round(time.perf_counter() - started_at, 2)
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={
                        "status": "error",
                        "reply_text": "Descriptions must be within 200 characters.",
                        "low_match": None,
                        "spots": [],
                        "elapsed_seconds": elapsed,
                    },
                )
        total_len = sum(len(p) for p in cleaned_places) + len(cleaned_query)
        if total_len > 1200:
            elapsed = round(time.perf_counter() - started_at, 2)
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={
                    "status": "error",
                    "reply_text": "Total input must be within 1200 characters.",
                    "low_match": None,
                    "spots": [],
                    "elapsed_seconds": elapsed,
                },
            )
        if len(cleaned_places) == 1:
            agent_input = cleaned_places[0]
        else:
            agent_input = "\n".join(
                f"Place {idx}: {place}" for idx, place in enumerate(cleaned_places, start=1)
            )
        if cleaned_query:
            agent_input = f"{agent_input}\n{cleaned_query}"
    else:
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

        is_url = cleaned_query.startswith("http://") or cleaned_query.startswith("https://")
        if is_url and len(cleaned_query) > 600:
            elapsed = round(time.perf_counter() - started_at, 2)
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={
                    "status": "error",
                    "reply_text": "Links must be within 600 characters.",
                    "low_match": None,
                    "spots": [],
                    "elapsed_seconds": elapsed,
                },
            )
        elif not is_url and len(cleaned_query) > 200:
            elapsed = round(time.perf_counter() - started_at, 2)
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={
                    "status": "error",
                    "reply_text": "Descriptions must be within 200 characters.",
                    "low_match": None,
                    "spots": [],
                    "elapsed_seconds": elapsed,
                },
            )

        if len(cleaned_query) > 1200:
            elapsed = round(time.perf_counter() - started_at, 2)
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={
                    "status": "error",
                    "reply_text": "Total input must be within 1200 characters.",
                    "low_match": None,
                    "spots": [],
                    "elapsed_seconds": elapsed,
                },
            )
        agent_input = cleaned_query

    imported_list: dict[str, Any] | None = None
    single_candidate: str | None = None
    trailing_note = ""

    if payload.places is not None:
        if len(cleaned_places) == 1:
            single_candidate = cleaned_places[0]
            trailing_note = cleaned_query
    else:
        single_candidate = cleaned_query

    if single_candidate and (
        single_candidate.startswith("http://") or single_candidate.startswith("https://")
    ):
        parts = single_candidate.split(None, 1)
        url_token = parts[0]
        extra_note = parts[1].strip() if len(parts) > 1 else ""
        combined_note = " ".join(x for x in (extra_note, trailing_note) if x)
        try:
            list_result = await asyncio.to_thread(resolve_saved_list, url_token)
        except ListUnreadable:
            elapsed = round(time.perf_counter() - started_at, 2)
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={
                    "status": "error",
                    "reply_text": "I couldn't read this saved list. It may be private or unsupported. Please paste up to 3 place links or names instead.",
                    "low_match": None,
                    "spots": [],
                    "needs_web": False,
                    "elapsed_seconds": elapsed,
                },
            )
        if list_result is not None:
            raw_places = list_result.get("places") or []
            valid_places: list[dict[str, str]] = []
            seen_list_names: set[str] = set()

            for p in raw_places:
                if isinstance(p, dict):
                    name = str(p.get("name") or "").strip()
                    details = str(p.get("details") or "").strip()
                else:
                    name = str(p).strip()
                    details = ""

                if not name:
                    continue
                norm_name = name.lower()
                if norm_name in seen_list_names:
                    continue
                seen_list_names.add(norm_name)
                valid_places.append({"name": name, "details": details})

            imported_names = [vp["name"] for vp in valid_places]
            formatted_place_lines = [
                f"Place {idx}: {vp['name']} ({vp['details']})"
                if vp["details"]
                else f"Place {idx}: {vp['name']}"
                for idx, vp in enumerate(valid_places, start=1)
            ]

            raw_title = list_result.get("title")
            clean_title = raw_title
            if isinstance(raw_title, str) and raw_title.startswith("@") and ":" in raw_title:
                clean_title = re.sub(r"^@[^:]+:\s*", "", raw_title).strip()

            imported_list = {
                "title": clean_title,
                "count": len(imported_names),
                "total": list_result.get("total", len(imported_names)),
                "names": imported_names,
            }

            if len(valid_places) == 1:
                vp0 = valid_places[0]
                agent_input = (
                    f"{vp0['name']} ({vp0['details']})"
                    if vp0["details"]
                    else vp0["name"]
                )
            else:
                agent_input = "\n".join(formatted_place_lines)

            if combined_note:
                agent_input = f"{agent_input}\n{combined_note}"

    user_id = str(uuid.uuid4())
    session_id = str(uuid.uuid4())
    abort_signal = asyncio.Event()

    await session_service.create_session(
        app_name=APP_NAME,
        user_id=user_id,
        session_id=session_id,
    )

    last_search_result: dict[str, Any] | None = None
    last_search_args: dict[str, Any] | None = None
    last_combine_result: dict[str, Any] | None = None
    reply_text_parts: list[str] = []

    _, output_lang_name = _resolve_lang(payload.lang)
    model_message_text = f"{agent_input}\nOutput language: {output_lang_name}"

    async def _execute_agent():
        nonlocal last_search_result, last_search_args, last_combine_result
        new_message = types.Content(
            role="user",
            parts=[types.Part.from_text(text=model_message_text)],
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

                # Collect function tool calls to extract arguments
                for fc in event.get_function_calls():
                    if fc.name == "search_jeju_spots" and isinstance(fc.args, dict):
                        last_search_args = {
                            "category": str(fc.args.get("category", "all") or "all"),
                            "mood_tags": [str(m) for m in (fc.args.get("mood_tags") or [])],
                            "purpose_tags": [str(p) for p in (fc.args.get("purpose_tags") or [])],
                        }

                # Collect function tool responses
                for fr in event.get_function_responses():
                    if fr.name == "search_jeju_spots" and isinstance(fr.response, dict):
                        last_search_result = fr.response
                    elif fr.name == "combine_taste_profiles" and isinstance(fr.response, dict):
                        last_combine_result = fr.response

                # Collect final reply text
                if event.is_final_response() and event.content and event.content.parts:
                    for part in event.content.parts:
                        # Exclude internal thought parts if any
                        if getattr(part, "thought", False):
                            continue
                        if part.text:
                            reply_text_parts.append(part.text)

    try:
        await asyncio.wait_for(_execute_agent(), timeout=45.0)
    except asyncio.TimeoutError:
        abort_signal.set()
        elapsed = round(time.perf_counter() - started_at, 2)
        return JSONResponse(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            content={
                "status": "error",
                "reply_text": "The request timed out after 45 seconds. Please try again.",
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

    combined_profile = (
        last_combine_result.get("combined")
        if isinstance(last_combine_result, dict)
        else None
    )
    expected_place_names: list[str | None] = []
    if imported_list is not None and isinstance(imported_list.get("names"), list):
        expected_place_names = [str(n).strip() or None for n in imported_list["names"]]
    elif payload.places is not None:
        expected_place_names = [
            None if (p.startswith("http://") or p.startswith("https://")) else p
            for p in cleaned_places
        ]

    raw_place_profiles = (
        last_combine_result.get("places")
        if isinstance(last_combine_result, dict)
        else None
    )
    place_profiles: list[dict[str, Any]] | None = None
    if isinstance(raw_place_profiles, list):
        deduped_profiles: list[dict[str, Any]] = []
        seen_profile_names: set[str] = set()
        for idx, item in enumerate(raw_place_profiles):
            if not isinstance(item, dict):
                continue
            item_copy = dict(item)
            item_name = str(item_copy.get("name") or "").strip()
            if (
                not item_name
                and idx < len(expected_place_names)
                and expected_place_names[idx]
            ):
                item_name = expected_place_names[idx]
                item_copy["name"] = item_name
            norm_key = item_name.lower()
            if norm_key:
                if norm_key in seen_profile_names:
                    continue
                seen_profile_names.add(norm_key)
            deduped_profiles.append(item_copy)
        place_profiles = deduped_profiles

    profile = combined_profile if combined_profile is not None else last_search_args
    force_web = os.getenv("FORCE_WEB_FALLBACK") == "1"
    if profile is not None:
        needs_web = True if force_web else (low_match is True)
    else:
        needs_web = False

    elapsed = round(time.perf_counter() - started_at, 2)
    return {
        "status": "ok",
        "reply_text": reply_text,
        "low_match": low_match,
        "spots": spots_list,
        "profile": profile,
        "combined_profile": combined_profile,
        "place_profiles": place_profiles,
        "imported_list": imported_list,
        "needs_web": needs_web,
        "elapsed_seconds": elapsed,
    }


@app.post("/api/web-picks")
async def web_picks(payload: WebPicksRequest):
    """Fetches real-time web-grounded recommendations using Web Scout agent."""
    started_at = time.perf_counter()

    if payload.profile is None:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "status": "error",
                "message": "Missing taste profile.",
                "picks": [],
                "sources": [],
                "search_suggestions_html": None,
            },
        )

    cat_raw = payload.profile.category
    moods_raw = payload.profile.mood_tags
    purposes_raw = payload.profile.purpose_tags

    if not isinstance(cat_raw, str) or cat_raw not in VALID_CATEGORIES:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "status": "error",
                "message": "Invalid category in taste profile.",
                "picks": [],
                "sources": [],
                "search_suggestions_html": None,
            },
        )

    if (
        not isinstance(moods_raw, list)
        or len(moods_raw) > 3
        or not all(isinstance(m, str) and m in VALID_MOODS for m in moods_raw)
    ):
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "status": "error",
                "message": "Invalid mood_tags in taste profile.",
                "picks": [],
                "sources": [],
                "search_suggestions_html": None,
            },
        )

    if (
        not isinstance(purposes_raw, list)
        or len(purposes_raw) > 3
        or not all(isinstance(p, str) and p in VALID_PURPOSES for p in purposes_raw)
    ):
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "status": "error",
                "message": "Invalid purpose_tags in taste profile.",
                "picks": [],
                "sources": [],
                "search_suggestions_html": None,
            },
        )

    # Check daily rate limit
    if not _check_and_increment_daily_cap():
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={
                "status": "error",
                "message": "Web search is resting for today. Try again tomorrow.",
            },
        )

    _, output_lang_name = _resolve_lang(payload.lang)
    mood_str = ", ".join(moods_raw)
    purpose_str = ", ".join(purposes_raw)
    scout_category = "all" if cat_raw == "food" else cat_raw
    prompt_text = (
        f"Taste profile: mood={mood_str}; purpose={purpose_str}; category={scout_category}. "
        f"Find places in Jeju.\n"
        f"Output language for the 'why' field: {output_lang_name}. "
        f"Keep name_en, name_ko, area, and all JSON keys unchanged."
    )

    user_id = str(uuid.uuid4())
    session_id = str(uuid.uuid4())
    abort_signal = asyncio.Event()

    await session_service.create_session(
        app_name=APP_NAME,
        user_id=user_id,
        session_id=session_id,
    )

    collected_events: list[Event] = []
    reply_text_parts: list[str] = []

    async def _execute_web_scout():
        new_message = types.Content(
            role="user",
            parts=[types.Part.from_text(text=prompt_text)],
        )

        async with aclosing(
            web_scout_runner.run_async(
                user_id=user_id,
                session_id=session_id,
                new_message=new_message,
                abort_signal=abort_signal,
            )
        ) as event_stream:
            async for event in event_stream:
                if not isinstance(event, Event):
                    continue
                collected_events.append(event)
                if event.is_final_response() and event.content and event.content.parts:
                    for part in event.content.parts:
                        if getattr(part, "thought", False):
                            continue
                        if part.text:
                            reply_text_parts.append(part.text)

    try:
        await asyncio.wait_for(_execute_web_scout(), timeout=60.0)
    except asyncio.TimeoutError:
        abort_signal.set()
        return JSONResponse(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            content={
                "status": "error",
                "message": "The web search request timed out.",
                "picks": [],
                "sources": [],
                "search_suggestions_html": None,
            },
        )
    except Exception:
        abort_signal.set()
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content={
                "status": "error",
                "message": "Failed to scout web places at this time.",
                "picks": [],
                "sources": [],
                "search_suggestions_html": None,
            },
        )
    finally:
        try:
            await session_service.delete_session(
                app_name=APP_NAME,
                user_id=user_id,
                session_id=session_id,
            )
        except Exception:
            pass

    raw_output_text = "\n".join(reply_text_parts).strip()
    picks = _parse_web_scout_picks(raw_output_text)
    sources, search_suggestions_html = _extract_grounding_info(collected_events)

    elapsed = round(time.perf_counter() - started_at, 2)
    return {
        "status": "ok",
        "picks": picks,
        "sources": sources,
        "search_suggestions_html": search_suggestions_html,
        "elapsed_seconds": elapsed,
    }

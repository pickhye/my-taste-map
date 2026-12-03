"""Tools for the My Taste Map agent.

This module provides three tools:
1. parse_place_input: Extracts place names from plain text or Google Maps URLs.
2. search_jeju_spots: Searches curated Jeju spots matching category and tags.
3. build_maps_link: Builds a Google Maps search link without using an API key.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any
import urllib.parse
import httpx

DATA_PATH = Path(__file__).resolve().parent / "jeju_spots.json"

VALID_MOOD_TAGS: frozenset[str] = frozenset({"quiet", "cozy", "lively", "scenic"})
VALID_PURPOSE_TAGS: frozenset[str] = frozenset(
    {"work_study", "solo_dining", "walking", "chatting"}
)
VALID_ACCESS_TAGS: frozenset[str] = frozenset({"bus_accessible", "english_menu"})

ALLOWED_HOST_SUFFIXES: tuple[str, ...] = (
    "maps.app.goo.gl",
    "goo.gl",
    "maps.google.com",
    "maps.google.co.kr",
    "google.com",
    "google.co.kr",
)


def _is_allowed_google_maps_host(hostname: str | None) -> bool:
    """Checks whether the hostname is an allowed Google Maps host or subdomain."""
    if not hostname:
        return False
    host = hostname.lower()
    for allowed in ALLOWED_HOST_SUFFIXES:
        if host == allowed or host.endswith("." + allowed):
            return True
    return False


def _extract_place_name_from_url(url: str) -> str | None:
    """Extracts a place name from a parsed Google Maps URL."""
    parsed = urllib.parse.urlparse(url)
    path = parsed.path

    # Case 1: /maps/place/<place_name>/...
    match_place = re.search(r"/maps/place/([^/]+)", path)
    if match_place:
        raw_name = match_place.group(1)
        name = urllib.parse.unquote_plus(raw_name).strip()
        if name and not re.match(r"^[-+]?\d+(\.\d+)?\s*,\s*[-+]?\d+(\.\d+)?$", name):
            return name

    # Case 2: /maps/search/<query>/...
    match_search = re.search(r"/maps/search/([^/]+)", path)
    if match_search:
        raw_name = match_search.group(1)
        name = urllib.parse.unquote_plus(raw_name).strip()
        if name and not re.match(r"^[-+]?\d+(\.\d+)?\s*,\s*[-+]?\d+(\.\d+)?$", name):
            return name

    # Case 3: query parameters 'q' or 'query'
    params = urllib.parse.parse_qs(parsed.query)
    for q_key in ("q", "query"):
        if q_key in params and params[q_key]:
            val = params[q_key][0].strip()
            if val and not re.match(r"^[-+]?\d+(\.\d+)?\s*,\s*[-+]?\d+(\.\d+)?$", val):
                return val

    return None


def parse_place_input(user_input: str) -> dict[str, Any]:
    """Parses user input to extract a place name.

    If the input contains a URL (such as a Google Maps short link or full URL),
    it validates the domain, follows HTTP redirects to find the target Google Maps
    page, and extracts the place name. If parsing fails, it returns an error status.
    If the input is plain text, it returns the text directly as the place name.

    Args:
        user_input: The raw string provided by the user (URL or place name).

    Returns:
        A dictionary with the parsed status and place name or error details.
    """
    raw_input = user_input.strip() if user_input else ""
    if not raw_input:
        return {"status": "error", "error_code": "LINK_PARSE_FAILED"}

    url_match = re.search(r"https?://\S+", raw_input)
    if not url_match:
        # Plain text input
        return {
            "status": "ok",
            "place_name": raw_input,
            "source": "text",
        }

    target_url = url_match.group(0)
    parsed_initial = urllib.parse.urlparse(target_url)

    if not _is_allowed_google_maps_host(parsed_initial.hostname):
        return {"status": "error", "error_code": "LINK_PARSE_FAILED"}

    try:
        # Follow redirects to get the final Google Maps URL
        with httpx.Client(
            follow_redirects=True,
            timeout=5.0,
            headers={"User-Agent": "Mozilla/5.0 (compatible; MyTasteMap/1.0)"},
        ) as client:
            response = client.get(target_url)
            final_url = str(response.url)
    except Exception:
        return {"status": "error", "error_code": "LINK_PARSE_FAILED"}

    parsed_final = urllib.parse.urlparse(final_url)
    if not _is_allowed_google_maps_host(parsed_final.hostname):
        return {"status": "error", "error_code": "LINK_PARSE_FAILED"}

    place_name = _extract_place_name_from_url(final_url)
    if not place_name:
        # Fallback: check initial URL if redirect did not yield place name
        place_name = _extract_place_name_from_url(target_url)

    if not place_name:
        return {"status": "error", "error_code": "LINK_PARSE_FAILED"}

    return {
        "status": "ok",
        "place_name": place_name,
        "source": "google_maps_link",
    }


def search_jeju_spots(
    category: str,
    mood_tags: list[str],
    purpose_tags: list[str],
    access_filters: list[str],
) -> dict[str, Any]:
    """Searches curated Jeju spots matching category and tags.

    Loads jeju_spots.json, filters candidates by category (if specified) and
    mandatory access_filters. Scores each spot based on the total number of
    matching mood_tags and purpose_tags (access_filters are not included in the score).
    Returns the top 3-5 spots sorted by score and curator rating. If the maximum
    tag match count among candidates is less than 2, low_match is set to true.

    Args:
        category: The spot category ("cafe", "restaurant", "walk", or "all").
        mood_tags: Requested mood tags (e.g. ["quiet", "cozy"]).
        purpose_tags: Requested purpose tags (e.g. ["work_study", "chatting"]).
        access_filters: Mandatory access tags (e.g. ["bus_accessible"]).

    Returns:
        A dictionary containing status, low_match indicator, max_match_count,
        and the list of matched spots.
    """
    try:
        with open(DATA_PATH, mode="r", encoding="utf-8") as f:
            spots: list[dict[str, Any]] = json.load(f)
    except Exception as e:
        return {"status": "error", "error_code": "DATA_LOAD_FAILED", "message": str(e)}

    # Normalize inputs against fixed vocabulary
    req_moods = {m.strip().lower() for m in (mood_tags or []) if m.strip().lower() in VALID_MOOD_TAGS}
    req_purposes = {p.strip().lower() for p in (purpose_tags or []) if p.strip().lower() in VALID_PURPOSE_TAGS}
    req_access = {a.strip().lower() for a in (access_filters or []) if a.strip().lower() in VALID_ACCESS_TAGS}

    clean_category = category.strip().lower() if category else "all"

    filtered_candidates: list[dict[str, Any]] = []

    for spot in spots:
        # 1. Category filter
        spot_category = str(spot.get("category", "")).strip().lower()
        if clean_category and clean_category != "all" and spot_category != clean_category:
            continue

        # 2. Mandatory access filter (access_tags can be empty list)
        spot_access = set(spot.get("access_tags") or [])
        if req_access and not req_access.issubset(spot_access):
            continue

        # 3. Score calculation based ONLY on mood_tags and purpose_tags
        spot_mood = set(spot.get("mood_tags") or [])
        spot_purpose = set(spot.get("purpose_tags") or [])

        matched_mood = spot_mood & req_moods
        matched_purpose = spot_purpose & req_purposes

        match_count = len(matched_mood) + len(matched_purpose)
        matched_tags = sorted(matched_mood | matched_purpose)

        spot_copy = dict(spot)
        spot_copy["match_count"] = match_count
        spot_copy["matched_tags"] = matched_tags
        filtered_candidates.append(spot_copy)

    # Sort candidates by match_count DESC, then curator_rating DESC
    filtered_candidates.sort(
        key=lambda s: (s["match_count"], s.get("curator_rating", 0.0)),
        reverse=True,
    )

    top_spots = filtered_candidates[:5]
    max_match = max((s["match_count"] for s in top_spots), default=0)
    low_match = max_match < 2

    return {
        "status": "ok",
        "low_match": low_match,
        "max_match_count": max_match,
        "spots": top_spots,
    }


def build_maps_link(spot_id: str) -> dict[str, Any]:
    """Builds a Google Maps search URL for a given curated Jeju spot without using an API key.

    Args:
        spot_id: Unique identifier of the spot (e.g. "walk_001").

    Returns:
        A dictionary with the generated Google Maps URL or an error status if not found.
    """
    clean_id = spot_id.strip() if spot_id else ""
    if not clean_id:
        return {"status": "error", "error_code": "SPOT_NOT_FOUND", "spot_id": spot_id}

    try:
        with open(DATA_PATH, mode="r", encoding="utf-8") as f:
            spots: list[dict[str, Any]] = json.load(f)
    except Exception as e:
        return {"status": "error", "error_code": "DATA_LOAD_FAILED", "message": str(e)}

    target_spot: dict[str, Any] | None = None
    for spot in spots:
        if spot.get("id") == clean_id:
            target_spot = spot
            break

    if not target_spot:
        return {"status": "error", "error_code": "SPOT_NOT_FOUND", "spot_id": clean_id}

    name_ko = target_spot.get("name_ko", "")
    query = f"{name_ko} 제주".strip()
    encoded_query = urllib.parse.quote_plus(query)
    maps_url = f"https://www.google.com/maps/search/?api=1&query={encoded_query}"

    return {
        "status": "ok",
        "spot_id": target_spot["id"],
        "name_ko": target_spot.get("name_ko", ""),
        "name_en": target_spot.get("name_en", ""),
        "maps_url": maps_url,
    }

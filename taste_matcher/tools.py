"""Tools for the My Taste Map agent.

This module provides four tools:
1. parse_place_input: Extracts place names from plain text or Google Maps URLs.
2. combine_taste_profiles: Combines taste tags from multiple places into one profile.
3. search_jeju_spots: Searches curated Jeju spots matching category and tags.
4. build_maps_link: Builds a Google Maps search link without using an API key.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any
import urllib.parse
import httpx

DATA_PATH = Path(__file__).resolve().parent / "jeju_spots.json"

VALID_CATEGORIES: frozenset[str] = frozenset({"cafe", "restaurant", "walk"})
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


def combine_taste_profiles(places: list[dict[str, Any]]) -> dict[str, Any]:
    """Combines taste profiles from up to 5 places into a single taste profile.

    Validates each place's category, mood_tags, and purpose_tags against the
    fixed vocabulary and discards any values outside it. Counts how many
    places include each tag, prioritizing tags that appear in 2 or more places
    (or falling back to the most frequent tags if none appear in 2+ places),
    selecting up to 2 mood_tags and up to 2 purpose_tags with ties broken by
    input order. Sets combined category by majority vote across non-empty valid
    categories, otherwise "all".

    Args:
        places: List of up to 5 place dictionaries, each with keys:
            - name (str): Place name.
            - category (str): One of "cafe", "restaurant", "walk".
            - mood_tags (list[str]): Subset of ["quiet", "cozy", "lively", "scenic"].
            - purpose_tags (list[str]): Subset of ["work_study", "solo_dining", "walking", "chatting"].

    Returns:
        A dictionary with keys "combined" and "places".
    """
    raw_places = places[:5] if isinstance(places, list) else []
    normalized_places: list[dict[str, Any]] = []

    mood_counts: dict[str, int] = {}
    mood_order: list[str] = []
    purpose_counts: dict[str, int] = {}
    purpose_order: list[str] = []
    valid_place_categories: list[str] = []

    for item in raw_places:
        if not isinstance(item, dict):
            continue

        raw_name = item.get("name")
        name = str(raw_name).strip() if raw_name is not None else ""

        raw_cat = item.get("category")
        cat_clean = str(raw_cat).strip().lower() if raw_cat is not None else ""
        category = cat_clean if cat_clean in VALID_CATEGORIES else ""
        # Deduplicate tags within a single place while preserving input order
        raw_moods = item.get("mood_tags")
        place_moods: list[str] = []
        if isinstance(raw_moods, list):
            for m in raw_moods:
                if not isinstance(m, str):
                    continue
                tag = m.strip().lower()
                if tag in VALID_MOOD_TAGS and tag not in place_moods:
                    place_moods.append(tag)

        raw_purposes = item.get("purpose_tags")
        place_purposes: list[str] = []
        if isinstance(raw_purposes, list):
            for p in raw_purposes:
                if not isinstance(p, str):
                    continue
                tag = p.strip().lower()
                if tag in VALID_PURPOSE_TAGS and tag not in place_purposes:
                    place_purposes.append(tag)

        is_skipped = (len(place_moods) == 0 and len(place_purposes) == 0)
        if not is_skipped:
            valid_place_categories.append(category)
            for tag in place_moods:
                if tag not in mood_counts:
                    mood_order.append(tag)
                    mood_counts[tag] = 0
                mood_counts[tag] += 1

            for tag in place_purposes:
                if tag not in purpose_counts:
                    purpose_order.append(tag)
                    purpose_counts[tag] = 0
                purpose_counts[tag] += 1

        normalized_places.append(
            {
                "name": name,
                "category": category,
                "mood_tags": place_moods,
                "purpose_tags": place_purposes,
                "skipped": is_skipped,
            }
        )

    def _select_top_tags(counts: dict[str, int], order: list[str]) -> list[str]:
        repeated = [t for t in order if counts[t] >= 2]
        candidates = repeated if repeated else order
        return sorted(candidates, key=lambda t: (-counts[t], order.index(t)))[:2]

    combined_moods = _select_top_tags(mood_counts, mood_order)
    combined_purposes = _select_top_tags(purpose_counts, purpose_order)

    # Food group rule: if all non-empty categories are cafe/restaurant -> "food";
    # otherwise fall back to majority vote.
    non_empty_categories = [c for c in valid_place_categories if c in VALID_CATEGORIES]
    total_non_empty = len(non_empty_categories)
    combined_category = "all"
    if total_non_empty > 0:
        if all(c in {"cafe", "restaurant"} for c in non_empty_categories):
            combined_category = "food"
        else:
            cat_counts: dict[str, int] = {}
            for c in non_empty_categories:
                cat_counts[c] = cat_counts.get(c, 0) + 1
            majority_threshold = (total_non_empty // 2) + 1
            for c, count in cat_counts.items():
                if count >= majority_threshold:
                    combined_category = c
                    break

    return {
        "combined": {
            "category": combined_category,
            "mood_tags": combined_moods,
            "purpose_tags": combined_purposes,
        },
        "places": normalized_places,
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
        category: The spot category ("cafe", "restaurant", "walk", "food", or "all").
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
        if clean_category == "food":
            if spot_category not in {"cafe", "restaurant"}:
                continue
        elif clean_category and clean_category != "all" and spot_category != clean_category:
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

    # Sort candidates by match_count DESC, exact category match DESC, then curator_rating DESC
    filtered_candidates.sort(
        key=lambda s: (
            s["match_count"],
            1
            if (
                clean_category in VALID_CATEGORIES
                and str(s.get("category", "")).strip().lower() == clean_category
            )
            else 0,
            s.get("curator_rating", 0.0),
        ),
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

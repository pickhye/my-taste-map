"""Experimental resolver for publicly shared Google Maps saved list links."""

from __future__ import annotations

import html
import json
import re
from typing import Any
import urllib.parse

import httpx

ALLOWED_HOST_SUFFIXES: tuple[str, ...] = (
    "maps.app.goo.gl",
    "goo.gl",
    "maps.google.com",
    "maps.google.co.kr",
    "google.com",
    "google.co.kr",
)

REQUEST_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

MAX_LIST_PLACES = 5


class ListUnreadable(Exception):
    """Raised when a Google Maps saved list cannot be read or parsed."""


def _is_allowed_google_maps_host(hostname: str | None) -> bool:
    """Checks whether the hostname is an allowed Google Maps host or subdomain."""
    if not hostname:
        return False
    host = hostname.lower()
    for allowed in ALLOWED_HOST_SUFFIXES:
        if host == allowed or host.endswith("." + allowed):
            return True
    return False


def _is_single_place_url(url: str) -> bool:
    """Returns True if the URL points to a single place or search rather than a list."""
    path = urllib.parse.urlparse(url).path
    return "/maps/place/" in path or "/maps/search/" in path


def _normalize_entitylist_url(url: str) -> str:
    """If the URL contains an 'hl' query parameter, replaces its value with 'en'."""
    parsed = urllib.parse.urlsplit(url)
    query_params = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    has_hl = any(k == "hl" for k, _ in query_params)
    if has_hl:
        new_params = [(k, "en" if k == "hl" else v) for k, v in query_params]
        new_query = urllib.parse.urlencode(new_params)
        return urllib.parse.urlunsplit(
            (parsed.scheme, parsed.netloc, parsed.path, new_query, parsed.fragment)
        )
    return url


def _find_entitylist_url(body: str, base_url: str) -> str | None:
    """Finds the preloaded entitylist/getlist URL embedded in the HTML."""
    unescaped = html.unescape(body)
    patterns = (
        r'(https?://[^"\'\s<>]*entitylist/getlist[^"\'\s<>]*)',
        r'(/maps/preview/entitylist/getlist[^"\'\s<>]*)',
    )
    for pat in patterns:
        match = re.search(pat, unescaped)
        if match:
            raw_url = match.group(1).replace("\\u0026", "&").replace("\\/", "/")
            return urllib.parse.urljoin(base_url, raw_url)
    return None


def _parse_entitylist_places(raw_text: str) -> tuple[str | None, list[dict[str, str]], int]:
    """Parses Google Maps entitylist/getlist XSSI-prefixed JSON response."""
    cleaned = raw_text.lstrip()
    if cleaned.startswith(")]}'"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[4:]

    try:
        data = json.loads(cleaned)
    except Exception as exc:
        raise ListUnreadable("Failed to parse saved list JSON.") from exc

    list_title: str | None = None
    places: list[dict[str, str]] = []

    if isinstance(data, list) and data and isinstance(data[0], list):
        root = data[0]
        if len(root) > 4 and isinstance(root[4], str) and root[4].strip():
            list_title = root[4].strip()

        for elem in root:
            if isinstance(elem, list) and elem and all(isinstance(x, list) for x in elem[:3]):
                extracted: list[dict[str, str]] = []
                seen_names: set[str] = set()
                for entry in elem:
                    if not isinstance(entry, list):
                        continue
                    if len(entry) > 2 and isinstance(entry[2], str) and entry[2].strip():
                        if len(entry) > 1 and isinstance(entry[1], list):
                            name = entry[2].strip()
                            norm_name = name.lower()
                            if norm_name not in seen_names:
                                seen_names.add(norm_name)
                                details_parts: list[str] = []
                                meta = entry[1]
                                if len(meta) > 4 and isinstance(meta[4], str) and meta[4].strip():
                                    details_parts.append(meta[4].strip())
                                if len(meta) > 2 and isinstance(meta[2], str) and meta[2].strip():
                                    clean_addr = " ".join(meta[2].split())
                                    if clean_addr:
                                        details_parts.append(clean_addr)
                                if len(entry) > 3 and isinstance(entry[3], str) and entry[3].strip():
                                    clean_note = " ".join(entry[3].split())
                                    if clean_note:
                                        details_parts.append(clean_note)
                                details_str = ", ".join(details_parts)[:200]
                                extracted.append({"name": name, "details": details_str})
                if extracted:
                    places = extracted
                    break

    return list_title, places[:MAX_LIST_PLACES], len(places)


def resolve_saved_list(url: str) -> dict[str, Any] | None:
    """Resolves a publicly shared Google Maps saved list URL into place names and details.

    Returns:
        - {"title": str | None, "places": list[dict[str, str]], "total": int} (up to 5 places) if the URL
          is a readable saved list.
        - None if the URL is not an allowed Google Maps link or points to a
          single place (/maps/place/ or /maps/search/).

    Raises:
        ListUnreadable: If the saved list is private, empty, invalid, blocked,
            or cannot be parsed.
    """
    raw = url.strip() if isinstance(url, str) else ""
    if not raw or not (raw.startswith("http://") or raw.startswith("https://")):
        return None

    parsed_initial = urllib.parse.urlparse(raw)
    if not _is_allowed_google_maps_host(parsed_initial.hostname):
        return None

    if _is_single_place_url(raw):
        return None

    try:
        with httpx.Client(
            follow_redirects=True,
            timeout=10.0,
            headers=REQUEST_HEADERS,
        ) as client:
            # Request 1: list share page (no retries)
            resp = client.get(raw)
            final_url = str(resp.url)

            parsed_final = urllib.parse.urlparse(final_url)
            if not _is_allowed_google_maps_host(parsed_final.hostname):
                raise ListUnreadable("Redirected to a disallowed host.")

            if _is_single_place_url(final_url):
                return None

            lower_final = final_url.lower()
            if (
                "consent.google" in lower_final
                or "accounts.google" in lower_final
                or "/sorry/" in lower_final
            ):
                raise ListUnreadable("List requires login or was blocked.")

            if resp.status_code != 200:
                raise ListUnreadable("Saved list link could not be loaded.")

            entity_url = _find_entitylist_url(resp.text, final_url)
            if not entity_url:
                raise ListUnreadable("Saved list data was not found.")

            parsed_entity = urllib.parse.urlparse(entity_url)
            if not _is_allowed_google_maps_host(parsed_entity.hostname):
                raise ListUnreadable("List endpoint host is not allowed.")

            entity_url = _normalize_entitylist_url(entity_url)

            # Request 2: entitylist/getlist JSON endpoint (no retries)
            resp2 = client.get(entity_url)
            if resp2.status_code != 200:
                raise ListUnreadable("Saved list endpoint returned an error.")

            list_title, places, total = _parse_entitylist_places(resp2.text)
            if not places:
                raise ListUnreadable("Saved list is empty or unreadable.")

            return {
                "title": list_title,
                "places": places,
                "total": total,
            }
    except ListUnreadable:
        raise
    except Exception as exc:
        raise ListUnreadable("Network or parsing error while reading saved list.") from exc

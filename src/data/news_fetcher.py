"""Crypto market news fetcher using CryptoPanic API or public RSS feeds with TTL caching."""

from __future__ import annotations

import logging
import os
import time
import xml.etree.ElementTree as ET
from typing import Any, Callable

import httpx

logger = logging.getLogger(__name__)

CRYPTOPANIC_API_URL = "https://cryptopanic.com/api/v1/posts/"
DEFAULT_RSS_FEEDS: list[str] = [
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "https://cointelegraph.com/rss",
]


class NewsFetcher:
    """Fetches recent crypto headlines with in-memory TTL cache and offline fallback."""

    def __init__(
        self,
        cryptopanic_api_key: str | None = None,
        rss_urls: list[str] | None = None,
        ttl_seconds: float = 600.0,
        timeout: float = 5.0,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        env_key = os.getenv("CRYPTOPANIC_API_KEY", "").strip()
        self.cryptopanic_api_key = (
            cryptopanic_api_key.strip()
            if cryptopanic_api_key is not None
            else (env_key or None)
        )
        self.rss_urls = list(rss_urls) if rss_urls is not None else list(DEFAULT_RSS_FEEDS)
        self.ttl_seconds = ttl_seconds
        self.timeout = timeout
        self.clock = clock

        self._cache: dict[tuple[str, ...], tuple[float, list[str]]] = {}
        self._owns_client = client is None
        if client is not None:
            self._client = client
        else:
            client_kwargs: dict[str, Any] = {"timeout": self.timeout, "follow_redirects": True}
            if transport is not None:
                client_kwargs["transport"] = transport
            self._client = httpx.Client(**client_kwargs)

    def __enter__(self) -> "NewsFetcher":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def clear_cache(self) -> None:
        self._cache.clear()

    def fetch_headlines(
        self,
        limit: int = 10,
        currencies: list[str] | None = None,
        force_refresh: bool = False,
    ) -> list[str]:
        """Return recent crypto market headlines, falling back to `[]` if offline/error."""
        if limit <= 0:
            return []

        cache_key = tuple(sorted(c.upper() for c in currencies)) if currencies else ()
        now = self.clock()

        if not force_refresh and cache_key in self._cache:
            cached_at, cached_headlines = self._cache[cache_key]
            if (now - cached_at) < self.ttl_seconds:
                return cached_headlines[:limit]

        headlines: list[str] = []
        if self.cryptopanic_api_key:
            headlines = self._fetch_cryptopanic(currencies=currencies)

        if not headlines:
            headlines = self._fetch_rss_feeds()

        deduped = self._deduplicate(headlines)
        if deduped:
            self._cache[cache_key] = (now, deduped)
            return deduped[:limit]

        return []

    def _fetch_cryptopanic(self, currencies: list[str] | None = None) -> list[str]:
        params: dict[str, str] = {
            "auth_token": self.cryptopanic_api_key or "",
            "public": "true",
        }
        if currencies:
            params["currencies"] = ",".join(c.upper() for c in currencies)

        try:
            response = self._client.get(CRYPTOPANIC_API_URL, params=params)
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:
            logger.warning("CryptoPanic fetch failed: %s", exc)
            return []

        results = payload.get("results") or []
        headlines: list[str] = []
        for item in results:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "").strip()
            if not title:
                continue
            source = item.get("source")
            source_title = ""
            if isinstance(source, dict):
                source_title = str(source.get("title") or "").strip()
            headlines.append(f"[{source_title}] {title}" if source_title else title)
        return headlines

    def _fetch_rss_feeds(self) -> list[str]:
        headlines: list[str] = []
        for url in self.rss_urls:
            try:
                response = self._client.get(url)
                response.raise_for_status()
                headlines.extend(self._parse_rss_xml(response.text))
            except Exception as exc:
                logger.warning("RSS feed fetch failed for %s: %s", url, exc)
                continue
        return headlines

    @staticmethod
    def _parse_rss_xml(xml_text: str) -> list[str]:
        """Parse RSS 2.0 `<item><title>` or Atom `<entry><title>` XML payloads."""
        if not xml_text or not xml_text.strip():
            return []
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError as exc:
            logger.warning("Failed to parse RSS XML: %s", exc)
            return []

        titles: list[str] = []

        # RSS 2.0: channel/item/title
        for item in root.findall(".//item"):
            title_el = item.find("title")
            if title_el is not None and title_el.text:
                text = " ".join(title_el.text.split())
                if text:
                    titles.append(text)

        # Atom fallback (handles default XML namespace)
        if not titles:
            for elem in root.iter():
                if elem.tag.endswith("entry"):
                    for child in elem:
                        if child.tag.endswith("title") and child.text:
                            text = " ".join(child.text.split())
                            if text:
                                titles.append(text)
                            break

        return titles

    @staticmethod
    def _deduplicate(items: list[str]) -> list[str]:
        seen: set[str] = set()
        unique: list[str] = []
        for item in items:
            key = item.strip().lower()
            if key and key not in seen:
                seen.add(key)
                unique.append(item.strip())
        return unique

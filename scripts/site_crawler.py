"""
Site crawler for MutualFund-LLM.

Collects public mutual fund educational content from selected websites using
requests and BeautifulSoup. Saves extracted text into data/raw/html/.

No Selenium, no LLM APIs, no pretrained models.
"""

import logging
import re
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Deque, Dict, List, Set, Tuple
from urllib.parse import urljoin, urlparse, urlunparse

import requests
from bs4 import BeautifulSoup


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


SEED_URLS: List[str] = [
    "https://www.amfiindia.com/investor",
    "https://www.mutualfundssahihai.com/en",
    "https://www.sbimf.com/en-us/learn",
    "https://www.hdfcfund.com/learn",
    "https://www.icicipruamc.com/learn",
]

MAX_DEPTH = 2
MAX_PAGES_PER_DOMAIN = 100
DELAY_SECONDS = 1.0
MIN_TEXT_LENGTH = 500

OUTPUT_DIR = Path("data/raw/html")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0 Safari/537.36"
    )
}

SKIP_KEYWORDS: List[str] = [
    "login",
    "signup",
    "cart",
    "download",
    ".pdf",
    "privacy",
    "terms",
    "contact",
    "career",
    "distributor",
    "wp-admin",
    "javascript:",
    "mailto:",
    "tel:",
]

KEEP_KEYWORDS: List[str] = [
    "investor",
    "learn",
    "knowledge",
    "education",
    "faq",
    "mutual",
    "sip",
    "nav",
    "risk",
    "fund",
    "elss",
    "scheme",
    "investment",
]


def normalize_url(url: str) -> str:
    """
    Normalize URL by removing fragments and trailing slashes.

    Args:
        url: Raw URL.

    Returns:
        Normalized URL.
    """
    parsed = urlparse(url)
    parsed = parsed._replace(fragment="")
    normalized = urlunparse(parsed)

    if normalized.endswith("/"):
        normalized = normalized[:-1]

    return normalized


def get_domain(url: str) -> str:
    """
    Return domain from URL.

    Args:
        url: URL string.

    Returns:
        Domain name.
    """
    return urlparse(url).netloc.lower()


def should_crawl(url: str) -> bool:
    """
    Decide whether a URL should be crawled.

    Args:
        url: URL to evaluate.

    Returns:
        True if URL is useful for mutual fund educational data.
    """
    url_lower = url.lower()

    if not url_lower.startswith(("http://", "https://")):
        return False

    if any(keyword in url_lower for keyword in SKIP_KEYWORDS):
        return False

    return any(keyword in url_lower for keyword in KEEP_KEYWORDS)


def clean_filename_part(text: str) -> str:
    """
    Convert text into safe filename component.

    Args:
        text: Raw text.

    Returns:
        Safe filename string.
    """
    text = text.lower()
    text = re.sub(r"https?://", "", text)
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text[:120] or "index"


def get_slug(url: str) -> str:
    """
    Generate filename slug from URL.

    Args:
        url: Page URL.

    Returns:
        File-safe slug.
    """
    parsed = urlparse(url)
    raw = f"{parsed.path}_{parsed.query}" if parsed.query else parsed.path
    return clean_filename_part(raw)


def extract_clean_text(html: str) -> str:
    """
    Extract readable text from HTML.

    Args:
        html: HTML response text.

    Returns:
        Clean readable text.
    """
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(
        [
            "script",
            "style",
            "nav",
            "header",
            "footer",
            "aside",
            "form",
            "meta",
            "noscript",
            "svg",
            "button",
        ]
    ):
        tag.decompose()

    raw_text = soup.get_text(separator="\n")
    lines = raw_text.split("\n")

    cleaned_lines: List[str] = []
    seen_lines: Set[str] = set()

    for line in lines:
        line = re.sub(r"\s+", " ", line).strip()

        if len(line) < 25:
            continue

        lower_line = line.lower()

        noisy_phrases = [
            "cookie",
            "copyright",
            "all rights reserved",
            "follow us",
            "subscribe",
            "read more",
            "click here",
        ]

        if any(phrase in lower_line for phrase in noisy_phrases):
            continue

        if line not in seen_lines:
            seen_lines.add(line)
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


def save_text(url: str, text: str) -> Path:
    """
    Save extracted text to data/raw/html.

    Args:
        url: Source URL.
        text: Extracted text.

    Returns:
        Saved file path.
    """
    domain = clean_filename_part(get_domain(url))
    slug = get_slug(url)
    filename = f"{domain}_{slug}.txt"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    file_path = OUTPUT_DIR / filename
    file_path.write_text(text, encoding="utf-8")

    return file_path


def extract_links(current_url: str, html: str) -> List[str]:
    """
    Extract same-domain useful links from a page.

    Args:
        current_url: Current page URL.
        html: HTML content.

    Returns:
        List of normalized URLs.
    """
    soup = BeautifulSoup(html, "html.parser")
    current_domain = get_domain(current_url)

    links: List[str] = []

    for anchor in soup.find_all("a", href=True):
        href = anchor.get("href", "").strip()
        next_url = normalize_url(urljoin(current_url, href))

        if get_domain(next_url) != current_domain:
            continue

        if should_crawl(next_url):
            links.append(next_url)

    return links


def crawl() -> None:
    """
    Crawl seed URLs and save educational mutual fund content.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    visited: Set[str] = set()
    failed_urls: List[str] = []
    domain_counts: Dict[str, int] = defaultdict(int)

    queue: Deque[Tuple[str, int]] = deque(
        (normalize_url(url), 0) for url in SEED_URLS
    )

    pages_saved = 0

    logger.info("Starting mutual fund site crawler...")

    while queue:
        current_url, depth = queue.popleft()
        current_url = normalize_url(current_url)

        if current_url in visited:
            continue

        domain = get_domain(current_url)

        if domain_counts[domain] >= MAX_PAGES_PER_DOMAIN:
            continue

        if depth > MAX_DEPTH:
            continue

        if depth > 0 and not should_crawl(current_url):
            continue

        visited.add(current_url)

        logger.info("Crawling depth=%s url=%s", depth, current_url)

        try:
            time.sleep(DELAY_SECONDS)

            response = requests.get(
                current_url,
                headers=HEADERS,
                timeout=15,
            )
            response.raise_for_status()

            content_type = response.headers.get("Content-Type", "").lower()

            if "text/html" not in content_type:
                logger.info("Skipping non-HTML page: %s", current_url)
                continue

            html = response.text
            text = extract_clean_text(html)

            if len(text) >= MIN_TEXT_LENGTH:
                saved_path = save_text(current_url, text)
                pages_saved += 1
                domain_counts[domain] += 1
                logger.info("Saved: %s", saved_path)
            else:
                logger.info("Skipped low-text page: %s", current_url)

            if depth < MAX_DEPTH:
                for link in extract_links(current_url, html):
                    if link not in visited:
                        queue.append((link, depth + 1))

        except requests.RequestException as exc:
            failed_urls.append(current_url)
            logger.warning("Request failed for %s: %s", current_url, exc)
        except Exception as exc:
            failed_urls.append(current_url)
            logger.exception("Unexpected error for %s: %s", current_url, exc)

    print("\n" + "=" * 40)
    print("Crawler Summary")
    print("=" * 40)
    print(f"Pages Visited: {len(visited)}")
    print(f"Pages Saved:   {pages_saved}")
    print(f"Failed URLs:   {len(failed_urls)}")
    print("-" * 40)

    print("Pages saved per domain:")
    for domain, count in sorted(domain_counts.items()):
        print(f"{domain}: {count}")

    if failed_urls:
        print("-" * 40)
        print("Failed URLs:")
        for url in failed_urls:
            print(url)

    print("=" * 40)


def main() -> None:
    """Run crawler."""
    crawl()


if __name__ == "__main__":
    main()
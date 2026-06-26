"""
Site crawler for MutualFund-LLM.

Collects public mutual fund educational content from selected websites using
requests, BeautifulSoup, and PyMuPDF (for PDFs). Saves extracted text into data/raw/.
"""

import logging
import re
import time
import socket
from collections import defaultdict, deque
from pathlib import Path
from typing import Deque, Dict, List, Set, Tuple, Optional
from urllib.parse import urljoin, urlparse, urlunparse
import json

import requests
from bs4 import BeautifulSoup

# Set strict global socket timeout to prevent forever-hanging connections (tarpits)
socket.setdefaulttimeout(10.0)

try:
    import fitz  # PyMuPDF
    has_pymupdf = True
except ImportError:
    has_pymupdf = False
    print("PyMuPDF not installed, PDF extraction will be skipped.")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# TIER 1 and TIER 2 Sources
SEED_URLS = [
    # Tier 1
    "https://zerodha.com/varsity/module/personalfinance/",
    "https://www.amfiindia.com/investor",
    "https://investor.sebi.gov.in/",
    "https://www.nseindia.com/invest",
    "https://www.bseindia.com/investors",
    "https://rbi.org.in/Scripts/bs_viewcontent.aspx?Id=3160",
    "https://www.sbimf.com/en-us/learn",
    "https://www.hdfcfund.com/learn",
    "https://www.icicipruamc.com/learn",
    "https://mf.nipponindiaim.com/investoreducation",
    "https://www.miraeassetmf.co.in/knowledge-center",
    "https://www.dspim.com/learn",
    
    # Tier 2
    "https://www.investopedia.com/mutual-funds-4427788",
    "https://www.morningstar.in/learn.aspx",
    "https://www.valueresearchonline.com/knowledge-center/",
    "https://www.etmoney.com/learn/",
    "https://groww.in/blog",
    "https://kuvera.in/blog/"
]

MAX_DEPTH = 3
MAX_PAGES_PER_DOMAIN = 150
DELAY_SECONDS = 0.5  # Slightly faster since we have timeouts

OUTPUT_DIR = Path("data/raw/json")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0 Safari/537.36"
    )
}

# Extensive skipping to avoid noisy pages
SKIP_KEYWORDS: List[str] = [
    "login", "signin", "signup", "register", "contact-us", "contact",
    "privacy", "terms", "policy", "career", "jobs", "newsroom", "press",
    "advertisement", "cookie", "cart", "checkout", "account",
    "calculator", "performance", "nav-history", "nav-details", "price", 
    "news", "scheme", "fund-details", "portfolio-holdings", "disclaimer",
    "historical-nav", "factsheet"
]

def normalize_url(url: str) -> str:
    parsed = urlparse(url)
    parsed = parsed._replace(fragment="")
    normalized = urlunparse(parsed)
    if normalized.endswith("/"):
        normalized = normalized[:-1]
    return normalized

def get_domain(url: str) -> str:
    return urlparse(url).netloc.lower()

# Skip media and binary files to save bandwidth and prevent hangs
NON_TEXT_EXTENSIONS = (
    ".mp4", ".mp3", ".avi", ".mov", ".zip", ".tar", ".gz", 
    ".png", ".jpg", ".jpeg", ".gif", ".xls", ".xlsx", 
    ".doc", ".docx", ".ppt", ".pptx", ".svg", ".dmg", ".exe"
)

def should_crawl(url: str) -> bool:
    url_lower = url.lower()
    if not url_lower.startswith(("http://", "https://")):
        return False
    if url_lower.endswith(NON_TEXT_EXTENSIONS):
        return False
    if any(keyword in url_lower for keyword in SKIP_KEYWORDS):
        return False
    return True

def clean_filename_part(text: str) -> str:
    text = text.lower()
    text = re.sub(r"https?://", "", text)
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text[:120] or "index"

def get_slug(url: str) -> str:
    parsed = urlparse(url)
    raw = f"{parsed.path}_{parsed.query}" if parsed.query else parsed.path
    return clean_filename_part(raw)

def extract_pdf_text(content: bytes) -> str:
    if not has_pymupdf:
        return ""
    try:
        doc = fitz.open(stream=content, filetype="pdf")
        text = ""
        for page in doc:
            text += page.get_text() + "\n"
        return text.strip()
    except Exception as e:
        logger.error(f"Failed to extract PDF: {e}")
        return ""

def extract_clean_text(html: str) -> Tuple[str, str]:
    """Returns (title, text)"""
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.string.strip() if soup.title and soup.title.string else ""
    
    # Remove irrelevant tags by class/id to catch share/social buttons and navigation
    noisy_patterns = re.compile(r"share|social|cookie|copyright|nav|menu|footer|sidebar|banner|ad-|widget|popup", re.I)
    
    for element in soup.find_all(attrs={"class": noisy_patterns}):
        element.decompose()
    for element in soup.find_all(attrs={"id": noisy_patterns}):
        element.decompose()

    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form", "meta", "noscript", "svg", "button", "iframe"]):
        tag.decompose()

    raw_text = soup.get_text(separator="\n")
    lines = raw_text.split("\n")

    cleaned_lines = []
    seen_lines = set()

    for line in lines:
        line = re.sub(r"\s+", " ", line).strip()
        if len(line) < 25:
            continue

        lower_line = line.lower()
        noisy_phrases = [
            "cookie", "copyright", "all rights reserved", "follow us",
            "subscribe", "read more", "click here", "share on",
            "tweet", "facebook", "twitter", "linkedin", "instagram"
        ]

        if any(phrase in lower_line for phrase in noisy_phrases):
            continue

        if line not in seen_lines:
            seen_lines.add(line)
            cleaned_lines.append(line)

    text = "\n".join(cleaned_lines)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n\s*\n', '\n', text)
    return title, text.strip()

def get_target_path(url: str) -> Path:
    domain = clean_filename_part(get_domain(url))
    slug = get_slug(url)
    filename = f"{domain}_{slug}.json"
    return OUTPUT_DIR / filename

def save_json(url: str, title: str, text: str) -> Path:
    file_path = get_target_path(url)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    data = {
        "url": url,
        "title": title,
        "content": text
    }
    
    file_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return file_path

def extract_links(current_url: str, html: str) -> List[str]:
    soup = BeautifulSoup(html, "html.parser")
    current_domain = get_domain(current_url)
    links = []

    for anchor in soup.find_all("a", href=True):
        href = anchor.get("href", "").strip()
        next_url = normalize_url(urljoin(current_url, href))
        
        # Prioritize keeping same domain
        if get_domain(next_url) != current_domain:
            continue
        links.append(next_url)

    return links

def crawl() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    visited: Set[str] = set()
    queue: Deque[Tuple[str, int]] = deque((normalize_url(url), 0) for url in SEED_URLS)
    domain_counts: Dict[str, int] = defaultdict(int)

    pages_visited = 0
    pages_saved = 0
    pages_skipped = 0
    failed_pages = 0

    logger.info("Starting robust educational crawler with fast timeouts...")

    while queue:
        current_url, depth = queue.popleft()
        current_url = normalize_url(current_url)

        if current_url in visited:
            continue
        visited.add(current_url)
        pages_visited += 1

        if not should_crawl(current_url):
            pages_skipped += 1
            continue

        domain = get_domain(current_url)
        if domain_counts[domain] >= MAX_PAGES_PER_DOMAIN:
            pages_skipped += 1
            continue

        if depth > MAX_DEPTH:
            continue

        # Skip crawling/downloading if the file already exists locally
        target_path = get_target_path(current_url)
        if target_path.exists():
            pages_skipped += 1
            domain_counts[domain] += 1
            # We still need to parse links for nested depths even if file exists!
            if depth < MAX_DEPTH:
                try:
                    with open(target_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    # We can't parse HTML links from text-only cached file, but if it was downloaded as HTML previously,
                    # we would have had the raw HTML. Since we only save clean text in the json, we can't extract new links.
                    # That is fine; we will just skip to the next.
                    # (To do full link traversal we'd need raw HTML, but skipping is better for speed/incremental resume)
                    pass
                except Exception:
                    pass
            continue

        logger.info(f"Crawling depth={depth} url={current_url}")

        try:
            time.sleep(DELAY_SECONDS)
            # Strict connect and read timeouts (3 seconds connection setup, 5 seconds read time)
            response = requests.get(current_url, headers=HEADERS, timeout=(3.05, 5))
            response.raise_for_status()

            content_type = response.headers.get("Content-Type", "").lower()
            
            title = ""
            text = ""
            
            if "application/pdf" in content_type or current_url.lower().endswith(".pdf"):
                logger.info(f"PDF detected: {current_url}")
                title = current_url.split("/")[-1]
                text = extract_pdf_text(response.content)
            elif "text/html" in content_type:
                html = response.text
                title, text = extract_clean_text(html)
                
                if depth < MAX_DEPTH:
                    for link in extract_links(current_url, html):
                        if link not in visited:
                            queue.append((link, depth + 1))
            else:
                pages_skipped += 1
                continue

            if not text or len(text.split()) < 100:
                pages_skipped += 1
                continue

            save_json(current_url, title, text)
            pages_saved += 1
            domain_counts[domain] += 1

        except Exception as exc:
            failed_pages += 1
            logger.warning(f"Failed {current_url}: {exc}")

    print("\n" + "=" * 40)
    print("Crawler Summary")
    print("=" * 40)
    print(f"Pages Visited: {pages_visited}")
    print(f"Pages Saved: {pages_saved}")
    print(f"Pages Skipped: {pages_skipped}")
    print(f"Failed Pages: {failed_pages}")
    print("=" * 40)

if __name__ == "__main__":
    crawl()
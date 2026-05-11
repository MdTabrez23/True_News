from dataclasses import dataclass
import html
from typing import Any, Dict, List
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

try:
    import feedparser
except ModuleNotFoundError:
    feedparser = None

RSS_FEEDS = [
    "https://feeds.bbci.co.uk/news/rss.xml",
    "https://rss.cnn.com/rss/cnn_latest.rss",
    "https://rss.nytimes.com/services/xml/rss/nyt/HomePage.xml",
]

MAX_FEED_ITEMS = 6
REQUEST_HEADERS = {"User-Agent": "TrueNewsDashboard/0.1 (+http://localhost)"}

@dataclass
class LiveArticle:
    title: str
    summary: str
    source: str
    published: str
    link: str
    prediction: str
    confidence: float
    evidence_terms: List[str]


def _normalize_entry(entry: Dict[str, Any], source: str) -> Dict[str, str]:
    title = entry.get("title", "Untitled")
    summary = entry.get("summary", entry.get("description", "No summary available."))
    published = entry.get("published", entry.get("updated", ""))
    link = entry.get("link", "")
    return {
        "title": title,
        "summary": summary,
        "published": published,
        "link": link,
        "source": source,
    }


def _tag_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def _child_text(element: ET.Element, name: str) -> str:
    for child in element:
        if _tag_name(child.tag) == name:
            return "".join(child.itertext()).strip()
    return ""


def _parse_rss_fallback(feed_url: str) -> tuple[str, List[Dict[str, str]]]:
    request = Request(feed_url, headers=REQUEST_HEADERS)
    with urlopen(request, timeout=10) as response:
        root = ET.fromstring(response.read())

    channel = root.find("channel")
    feed_node = channel if channel is not None else root
    source_name = _child_text(feed_node, "title") or feed_url
    entries: List[Dict[str, str]] = []

    for item in root.iter():
        tag = _tag_name(item.tag)
        if tag not in {"item", "entry"}:
            continue

        title = html.unescape(_child_text(item, "title") or "Untitled")
        summary = html.unescape(
            _child_text(item, "description")
            or _child_text(item, "summary")
            or _child_text(item, "content")
            or "No summary available."
        )
        published = _child_text(item, "pubdate") or _child_text(item, "published") or _child_text(item, "updated")
        link = _child_text(item, "link")
        if not link:
            for child in item:
                if _tag_name(child.tag) == "link" and child.attrib.get("href"):
                    link = child.attrib["href"]
                    break

        entries.append(
            {
                "title": title,
                "summary": summary,
                "published": published,
                "link": link,
                "source": source_name,
            }
        )

    return source_name, entries


def fetch_rss_articles(max_items: int = MAX_FEED_ITEMS) -> List[Dict[str, str]]:
    seen = set()
    articles: List[Dict[str, str]] = []

    for feed_url in RSS_FEEDS:
        if feedparser is not None:
            feed = feedparser.parse(feed_url, request_headers=REQUEST_HEADERS)
            source_name = feed.feed.get("title", feed_url)
            entries = [_normalize_entry(entry, source_name) for entry in feed.entries]
        else:
            _, entries = _parse_rss_fallback(feed_url)

        for normalized in entries:
            key = (normalized["title"], normalized["link"])
            if key in seen:
                continue
            seen.add(key)
            articles.append(normalized)
            if len(articles) >= max_items:
                break

        if len(articles) >= max_items:
            break

    return articles


def predict_articles(
    articles: List[Dict[str, str]],
    model: Any,
    vectorizer: Any,
    predictor: Any,
) -> List[LiveArticle]:
    live_articles: List[LiveArticle] = []

    for article in articles:
        result = predictor(article["summary"], model, vectorizer)
        live_articles.append(
            LiveArticle(
                title=article["title"],
                summary=article["summary"],
                source=article["source"],
                published=article["published"],
                link=article["link"],
                prediction=result["prediction"],
                confidence=result["confidence"] or 0.0,
                evidence_terms=result.get("evidence_terms", []),
            )
        )

    return live_articles


def refresh_live_news_sync(model: Any, vectorizer: Any, predictor: Any) -> List[LiveArticle]:
    articles = fetch_rss_articles()
    return predict_articles(articles, model, vectorizer, predictor)

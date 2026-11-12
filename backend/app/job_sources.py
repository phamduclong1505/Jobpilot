"""Nguon tin tuyen dung cong khai, khong can API key: Remotive, Arbeitnow, RemoteOK (JSON API)
va RSS bat ky (mac dinh We Work Remotely). Tat ca chuan hoa ve cung mot dang dict."""
import hashlib
import html
import re
import xml.etree.ElementTree as ET

import httpx

UA = {"User-Agent": "JobPilot/0.1 (job search assistant)"}
DEFAULT_RSS = "https://weworkremotely.com/categories/remote-programming-jobs.rss"


def _clean(s: str | None) -> str:
    """Bo HTML nhung GIU xuong dong (can cho chunking theo muc cua JD)."""
    s = html.unescape(s or "")
    s = re.sub(r"(?i)<\s*(br|/p|/li|/h\d|/div|li|h\d)[^>]*>", "\n", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"[ \t\r\f\v]+", " ", s)
    return re.sub(r"\n\s*\n+", "\n", s).strip()


def _job(source, title, company, location, url, tags, description, posted):
    jid = hashlib.md5(f"{source}|{url}".encode()).hexdigest()[:10]
    return {"id": jid, "source": source, "title": _clean(title), "company": _clean(company),
            "location": _clean(location) or "Remote", "url": url, "tags": list(tags or [])[:10],
            "description": _clean(description)[:8000], "posted_at": str(posted or "")[:10]}


def _match(job: dict, query: str) -> bool:
    words = [w for w in query.lower().split() if len(w) > 1]
    hay = f"{job['title']} {' '.join(job['tags'])} {job['description'][:800]}".lower()
    return not words or any(w in hay for w in words)


def _get(url, **kw):
    r = httpx.get(url, headers=UA, timeout=20, follow_redirects=True, **kw)
    r.raise_for_status()
    return r


def remotive(query: str, limit: int) -> list[dict]:
    data = _get("https://remotive.com/api/remote-jobs", params={"search": query, "limit": limit}).json()
    return [_job("remotive", j["title"], j["company_name"], j.get("candidate_required_location"),
                 j["url"], j.get("tags"), j.get("description"), j.get("publication_date"))
            for j in data.get("jobs", [])][:limit]


def arbeitnow(query: str, limit: int) -> list[dict]:
    data = _get("https://www.arbeitnow.com/api/job-board-api").json()
    jobs = [_job("arbeitnow", j["title"], j["company_name"], j.get("location"), j["url"],
                 j.get("tags"), j.get("description"), j.get("created_at")) for j in data.get("data", [])]
    return [j for j in jobs if _match(j, query)][:limit]


def remoteok(query: str, limit: int) -> list[dict]:
    data = _get("https://remoteok.com/api").json()
    jobs = [_job("remoteok", j.get("position"), j.get("company"), j.get("location"), j.get("url"),
                 j.get("tags"), j.get("description"), j.get("date"))
            for j in data if isinstance(j, dict) and j.get("position")]
    return [j for j in jobs if _match(j, query)][:limit]


def rss(url: str, query: str, limit: int) -> list[dict]:
    root = ET.fromstring(_get(url).content)
    jobs = []
    for item in root.iter("item"):
        title = item.findtext("title") or ""
        company, _, role = title.partition(": ")  # WWR: "Company: Role"
        if not role:
            company, role = "", title
        jobs.append(_job("rss", role, company, item.findtext("region"), item.findtext("link") or "",
                         [c.text for c in item.findall("category") if c.text],
                         item.findtext("description"), item.findtext("pubDate")))
    return [j for j in jobs if _match(j, query)][:limit]


SOURCES = {"remotive": remotive, "arbeitnow": arbeitnow, "remoteok": remoteok}

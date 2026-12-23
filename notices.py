"""官公需情報ポータルの一覧取得と正規化。"""
import json
import os
import re
import time
import threading
import http.client
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
JST = timezone(timedelta(hours=9))
DAY = timedelta(days=1)


def today():
    return datetime.now(JST).date()


def normalize(value):
    return unicodedata.normalize("NFKC", value or "").strip()


def compact(value):
    return "".join(normalize(value).split())


_request_slot = threading.Lock()
_next_start = 0.0
_cache_lock = threading.Lock()


def throttle():
    global _next_start
    with _request_slot:
        time.sleep(max(0, _next_start - time.monotonic()))
        _next_start = time.monotonic() + 0.45


def download(pref, start, end):
    query = urllib.parse.urlencode(dict(LG_Code=f"{pref:02}",
                                        CFT_Issue_Date=f"{start}/{end}", Count=1000))
    for attempt in range(4):
        try:
            throttle()
            with urllib.request.urlopen("https://www.kkj.go.jp/api/?" + query, timeout=55) as res:
                xml = res.read().decode("utf-8", "replace")
            root = ET.fromstring(re.sub('[\x00-\x08\x0b\x0c\x0e-\x1f]', '', xml))
            count = int(root.findtext(".//SearchHits"))
            rows = []
            for item in root.iter("SearchResult"):
                def field(name):
                    return normalize(item.findtext(name))
                issued = (field("CftIssueDate") or field("Date"))[:10]
                if not str(start) <= issued <= str(end):
                    issued = field("Date")[:10]
                rows.append(dict(issued=issued, pref=pref, key=field("Key"), title=field("ProjectName"),
                                 org=field("OrganizationName"), category=field("Category"),
                                 url=(item.findtext("ExternalDocumentURI") or "").strip(),
                                 body=field("ProjectDescription")))
            if len(rows) != min(count, 1000):
                raise ValueError("incomplete")
            return count, rows
        except (OSError, http.client.HTTPException, ET.ParseError, TypeError, ValueError, EOFError):
            if attempt == 3:
                raise RuntimeError(f"{pref:02} / {start}〜{end} の公告取得に失敗しました。") from None
            time.sleep(2 ** attempt)


def window(pref, start, end):
    count, rows = download(pref, start, end)
    if count < 1000:
        return rows
    if start == end:
        if count > len(rows):
            raise RuntimeError("1日分が取得上限を超えました。")
        return rows
    mid = start + DAY * ((end - start).days // 2)
    return window(pref, start, mid) + window(pref, mid + DAY, end)


def fetch(day, progress=lambda n, total: None, refresh=False):
    """再起動後も前回と重なる日を再利用する。全県成功後にだけ保存。"""
    with _cache_lock:
        folder = ROOT / "data"
        folder.mkdir(exist_ok=True)
        path = folder / f"{day}.json"
        if path.exists() and (not refresh or time.time() - path.stat().st_mtime < 21600):
            return json.loads(path.read_text(encoding="utf8"))
        start = day - 13 * DAY
        rows = []
        for n in range(14):
            previous = day - n * DAY
            saved = folder / f"{previous}.json"
            if saved.exists():
                old = json.loads(saved.read_text(encoding="utf8"))
                until = previous if previous < day else day - DAY
                rows = [r for r in old if str(start) <= r["issued"] <= str(until)]
                start = until + DAY
                break
        spans = []
        while start <= day:
            end = min(day, start + 6 * DAY)
            spans.append((start, end))
            start = end + DAY
        parts = {}
        with ThreadPoolExecutor(max_workers=3) as pool:
            tasks = {pool.submit(window, p, a, b): (p, a)
                     for p in range(1, 48) for a, b in spans}
            for future in as_completed(tasks):
                parts[tasks[future]] = future.result()
                progress(len(parts), len(tasks))
        rows.extend(row for k in sorted(parts) for row in parts[k])
        rows.sort(key=lambda r: (r["pref"], r["issued"]), reverse=True)
        temp = path.with_suffix(f".{os.getpid()}.tmp")
        temp.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf8")
        temp.replace(path)
        return rows


PORTAL = "www.p-portal.go.jp"


def portal_number(row):
    m = re.search(r"調達案件番号(\d{19})", row["body"]) if PORTAL in row["url"] else None
    return m[1] if m else ""


def title_key(value):
    return re.sub(r"[\W_]", "", compact(value))


def merge_portal(rows):
    """調達ポータルと発注機関のサイトに出た同じ公告を、本文の詳しい方へまとめる。"""
    sites = {}
    for row in rows:
        if PORTAL not in row["url"]:
            sites.setdefault(row["pref"], []).append(
                (title_key(row["title"]), title_key(row["body"][:800]), row))
    dropped, numbers = set(), {}
    for row in rows:
        number, key = portal_number(row), title_key(row["title"])
        if not number or len(key) < 8:
            continue
        same = [r for title, head, r in sites.get(row["pref"], [])
                if title == key or (title.endswith("pdf") and len(key) >= 12 and key in head)]
        # 同名が複数ある場合は別の案件かもしれないので、まとめない。
        if len(same) != 1 or id(same[0]) in dropped or id(same[0]) in numbers:
            continue
        keep, drop = (same[0], row) if len(same[0]["body"]) >= len(row["body"]) else (row, same[0])
        dropped.add(id(drop))
        numbers[id(keep)] = number
    return [dict(r, number=numbers[id(r)]) if id(r) in numbers else r
            for r in rows if id(r) not in dropped]


def prepare(rows, construction=False):
    seen = set()
    result = []
    for row in rows:
        if not construction and normalize(row["category"]) in ("工事", "2"):
            continue
        org, body, title = (compact(row[f]) for f in ("org", "body", "title"))
        identifiers = set()
        if row.get("key"):
            identifiers.add(("key", row["key"]))
        if org and body:
            identifiers.add(("body", org, body))
        if row["url"] and title:
            identifiers.add(("url", row["url"], title))
        duplicate = bool(seen & identifiers)
        seen.update(identifiers)
        if not duplicate:
            result.append(row)
    return merge_portal(result)

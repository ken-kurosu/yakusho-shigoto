"""Match, extract, and independently check claims against the notice."""
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from urllib.parse import urlsplit

from gemini import Gemini, ApiError, question, title_only
from notices import PORTAL, normalize, compact, portal_number, title_key

MISSING = "公告に記載なし"
STATUS = {"free": "資格なしでも出せそう", "register": "資格の登録が必要",
          "mismatch": "条件が合わない", "unknown": "公告だけでは不明"}
# 「参加資格は別紙参照」のような文は含めず、登録や格付けを求める文だけに当てはめる。
REGISTER = re.compile(r"(?:統一資格|参加(?:者|有)?資格|有資格者?|資格者名簿|業者登録|名簿)[^。]{0,120}?"
                      r"(?:格付|登載|登録され|認定を受け|を有する|有すること|有資格者であ|の資格を有)")
CLOSED = re.compile(r"契約(?:の)?結果|落札(?:者決定|者の公示|結果)|入札(?:の)?(?:中止|取消し?|取り止め|取りやめ)|"
                    r"(?:資料|仕様書)(?:の)?(?:閲覧|縦覧)(?:のみ|専用)|入札結果|見積合わ?せ結果|募集終了|契約締結状況")
# 件名からは分からない、契約相手を発表するだけの文書。
RESULT = re.compile(r"(?:契約の?相手方|落札者)[:は].{1,60}?(?:契約|落札)金額[:は]?金?[\d,]{4,}")
OPENING = re.compile(r"開\s*札\s*(?:の)?\s*(?:年月日|日\s*時|日|予定日)?[^。\d]{0,12}(?=令\s*和|R\d|20\d\d)")
DATE = re.compile(r"(?:(?:令\s*和|R)\s*(元|\d{1,2})|((?:19|20)\d\d))\s*[年./-]\s*(\d{1,2})\s*[月./-]\s*(\d{1,2})(?:\s*日|(?!\d))", re.I)
# 登録とは別に、会社がもともと満たしている必要がある条件。
MUST = re.compile("実績|経験|受託|受注|許可|免許|認定|認証|事務所|営業所|本店|支店|所在|有資格|資格を有する者|配置|法人")
ELSEWHERE = re.compile("(?:説明書|公告|仕様書|実施要領|募集要領|添付|別紙|以下のURL|上記URL).{0,24}(?:とおり|通り|参照|確認|による|よる)")


def parse_date(text):
    # 空白を詰めると「24 17:00」が「2417:00」になるため、詰めずに読む。
    m = DATE.search(normalize(text))
    if not m:
        return None
    era, year, month, day = m.groups()
    try:
        return date(2018 + int(era.replace("元", "1")) if era else int(year),
                    int(month), int(day))
    except ValueError:
        return None


def safe_url(value):
    # 取得元に「https://example.jphttps://example.jp/…」と二重になったURLがある。
    value = re.sub(r"^https?://[^/]*?(?=https?://)", "", value)
    try:
        parsed = urlsplit(value)
        if (parsed.scheme in {"http", "https"} and parsed.hostname and not parsed.username
                and not re.search(r'[\s\\\x00-\x1f]', value)):
            return value
    except ValueError:
        pass
    return ""


def excerpt(body, text, limit=180):
    """Only return text present in the NFKC source (including its whitespace)."""
    text = normalize(text)
    if 3 <= len(text) <= limit and text in body:
        return text
    return ""


def find_span(body, text):
    """For date and price citations only, recover the exact source spacing."""
    text = compact(text)
    if not 3 <= len(text) <= 180:
        return ""
    match = re.search(r"\s*".join(map(re.escape, text)), body)
    return excerpt(body, match[0]) if match else ""


def closed(title, body, evidence=""):
    return bool(CLOSED.search(compact(title)) or
                CLOSED.search(compact(excerpt(body, evidence))) or
                CLOSED.match(compact(body[:150])[:50]) or
                RESULT.search(compact(body[:600])))


def opened(body, day):
    """開札日が全て過ぎている公告は、申込の締切が読めなくても終わっている。"""
    days = [parse_date(body[m.end():m.end()+24]) for m in OPENING.finditer(body)]
    return bool(days) and all(d and d < day for d in days)


def expired_title(title, day):
    title = compact(title)
    for m in DATE.finditer(title):
        context = title[max(0, m.start()-12):m.start()] + title[m.end():m.end()+12]
        if re.search("申込締切|参加締切|提出期限|応募締切", context) and "質問" not in context:
            deadline = parse_date(m[0])
            if deadline and deadline < day:
                return True
    return False


def find_deadline(body, data):
    """(日付, 種類, 原文の引用, 根拠を確認できたか) を返す。"""
    kind, value = data.get("kind", ""), data.get("deadline", "")
    deadline = parse_date(value)
    quote = find_span(body, data.get("dateQuote"))
    if deadline and kind and not quote:
        # Use the actual sentence around an unambiguous date. Never invent year or month.
        matches = [m for m in DATE.finditer(body) if parse_date(m[0]) == deadline]
        if len(matches) == 1:
            m = matches[0]
            quote = body[max(0, m.start()-52):m.end()+30].strip()
    text = compact(quote)
    ok = bool(deadline and kind and quote
              and deadline in [parse_date(m[0]) for m in DATE.finditer(quote)]
              and re.search("提出|締|入札|参加|申込|申請|受付|必着|応募|受領|応札|説明会|現地|下見", text)
              and not re.search("公開終了|納入|履行|質問", kind)
              and (not re.search("開札", kind) or re.search("入札|提出|受領|締切|期限", kind))
              and not re.search(r"(公開終了日|開札日|履行期限|納入期限)[:は]?" + re.escape(compact(value)), text))
    return deadline, kind, quote, ok


def needs_retry(row, raw, day):
    """締切や資格が本文にありそうなのに取り出せていない公告だけ、もう一度読む。"""
    body = row["body"][:12000]
    data = {k: normalize(v) for k, v in raw.items() if isinstance(v, str)}
    if title_only(row) or data.get("exclude"):
        return False
    dated = any((d := parse_date(m[0])) and d >= day and
                re.search("提出|締切|申込|受付|受領|必着", compact(body[max(0, m.start()-60):m.end()+30]))
                for m in DATE.finditer(body))
    return (dated and not find_deadline(body, data)[3]) or (
        bool(REGISTER.search(compact(body))) and not find_span(body, data.get("quote")))


def merge_retry(row, first, second):
    """2回目は、1回目で根拠を確認できなかった項目だけに使う。"""
    body, result = row["body"][:12000], dict(first)
    clean = [{k: normalize(v) for k, v in raw.items() if isinstance(v, str)} for raw in (first, second)]
    if not find_deadline(body, clean[0])[3] and find_deadline(body, clean[1])[3]:
        result.update({k: second.get(k) for k in ("deadline", "kind", "dateQuote")})
    if not find_span(body, clean[0].get("quote")) and find_span(body, clean[1].get("quote")):
        result.update({k: second.get(k) for k in ("quote", "qualification", "status", "why")})
    return result


def card_for(api, row, profile, raw, day):
    body = row["body"][:12000]
    # 全文を読むと別の業種だった、という公告はここで外す。
    if closed(row["title"], body, raw.get("exclude")) or raw.get("fit") == "none" or opened(body, day):
        return None
    data = {key: normalize(val) for key, val in raw.items() if isinstance(val, str)}
    fields = {"qualification": "資格・等級・参加条件", "budget": "予算・上限額",
              "deadline": "参加申込または入札等の提出締切とその種類（公開終了日、履行期限や開札日は不可）"}
    claims, warnings = {}, []
    quote = find_span(body, data.get("quote"))
    budget_quote = find_span(body, data.get("budgetQuote"))
    record = find_span(body, data.get("record"))
    if not MUST.search(record) or re.search("指名停止|暴力団", record):
        record = ""
    if not MUST.search(quote) and not REGISTER.search(compact(quote)) and ELSEWHERE.search(compact(quote)):
        quote = ""
        data["elsewhere"] = True
    deadline, kind, date_quote, confirmed = find_deadline(body, data)
    if confirmed:
        claims["deadline"] = kind + " " + data["deadline"]
    elif data.get("deadline"):
        warnings.append("deadline")
        date_quote = ""
    if data.get("qualification") and quote:
        claims["qualification"] = data["qualification"]
    elif data.get("qualification"):
        warnings.append("qualification")
    amount = re.search(r"[\d,]{4,}|\d+(?=[億万千])", compact(data.get("budget")))
    if amount and amount[0] in compact(budget_quote):
        claims["budget"] = data["budget"]
    elif data.get("budget"):
        warnings.append("budget")

    checks = {k: question(f"公告本文に次の{fields[k]}が明記されているか。主張：{val}",
                          "主張の全てを本文の記述から直接確認できる。",
                          "記載がない、種類が違う、または推測を含む。")
              for k, val in claims.items()}
    if checks:
        scores = api.decide(body, checks)
        for field in checks:
            if scores[field] < .8:
                warnings.append(field)

    # 当日締切は、読んだ時点で時刻を過ぎていることが多く、準備も間に合わない。
    if "deadline" in claims and deadline <= day:
        return None
    if deadline and deadline < day:
        # 引用は確認できなくても、その日付が本文にあれば終了とみなす。
        if any(parse_date(m[0]) == deadline for m in DATE.finditer(body)):
            return None
        data["caution"] = f"受付が終わっている可能性があります（{kind} {data['deadline']}）。" + data.get("caution", "")
    status, why = judge(data, quote, warnings, profile)
    return dict(pref=row["pref"], org=row["org"], original=row["title"], url=safe_url(row["url"]),
                number=row.get("number") or portal_number(row),
                title=data.get("title") or row["title"], work=data.get("work", "")[:120] or MISSING,
                reason=data.get("reason", "")[:120] or MISSING, fit=data.get("fit", ""), area=data.get("area") or MISSING,
                caution=data.get("caution") or MISSING, status=status, why=why or MISSING,
                quote=quote, record=record, dateQuote=date_quote, budgetQuote=budget_quote,
                deadline=deadline.isoformat() if "deadline" in claims else "",
                kind=kind if "deadline" in claims else MISSING,
                qualification=claims.get("qualification", MISSING),
                budget=claims.get("budget", MISSING), warnings=warnings, titleOnly=title_only(row))


def judge(data, quote, warnings, profile):
    """AIの区分をそのまま使わず、引用の文言で確かめる。"""
    status, why, text = data.get("status"), data.get("why"), compact(quote)
    if data.get("elsewhere"):
        return "unknown", "応募条件は、入札説明書などの別の資料に書かれています。原文から確認してください。"
    # 登録を求める原文を引用できていれば、AIの要約に自信がなくても区分は変えない（要確認の印は残る）。
    if status in ("register", "unknown") and not profile["license"] and REGISTER.search(text):
        return "register", "登録が必要です。まだの場合は、締切までに申請が間に合うかをご確認ください。"
    if (not quote or status not in STATUS or "qualification" in warnings or
            (status == "mismatch" and not (profile["location"] or profile["license"]))):
        return "unknown", "応募条件の根拠を確認できません。原文を確認してください。"
    if status == "free":
        if not re.search("不要|不問|なくても|未登録|有しない|要しない|問わない|問いません|問わず", text):
            return "unknown", "登録が不要とは確認できません。"
        if not re.search("登録|資格|名簿", text):
            return "unknown", "登録の要否は原文をご確認ください。"
    # 「有資格者指名停止要綱による停止を受けていない」は、登録を求める文ではない。
    needed = re.sub(r"参加?有?資格者?(?:の)?指名停止", "", text)
    if status == "register" and not re.search("資格|登録|名簿|認定|認証|許可", needed):
        return "unknown", "登録が必要とは確認できません。ほかの応募条件は原文をご確認ください。"
    if status == "register" and not profile["license"]:
        why = "登録が必要です。まだの場合は、締切までに申請が間に合うかをご確認ください。"
    return status, why


def same_notice(a, b):
    """調達ポータルと発注機関のサイトで、件名の表記だけが違う同じ公告か。"""
    if a["pref"] != b["pref"] or not a["deadline"] or a["deadline"] != b["deadline"]:
        return False
    if (PORTAL in a["url"]) == (PORTAL in b["url"]):
        return False
    x, y = sorted((title_key(a["title"]), title_key(b["title"])), key=len)
    return len(x) >= 8 and x in y


def overview(rows, day):
    return {"date": str(day), "prefs": [r["pref"] for r in rows]}


def run(key, rows, profile, day, send):
    start = time.monotonic()
    api = Gemini(key)
    send("start", overview(rows, day))
    candidates = []
    excluded = failed = read = streak = 0
    # Interleave prefectures to keep the whole map active throughout the scan.
    order = sorted(range(len(rows)), key=lambda i: (i * 2654435761) % 2**32)
    with ThreadPoolExecutor(32) as pool:
        pending = {pool.submit(api.score, rows[i], profile["company"]): i for i in order}
        try:
            for f in as_completed(pending):
                idx = pending[f]
                try:
                    score = f.result()
                except (ApiError, KeyError, ValueError, TypeError) as error:
                    if isinstance(error, ApiError) and error.status in (400, 401, 403, 404):
                        raise
                    failed += 1
                    streak += 1
                    send("failed", idx)
                    # 利用枠切れなどが続いたら、再送を重ねて料金と時間を使う前に止める。
                    if streak >= 32:
                        raise ApiError(getattr(error, "status", 503))
                    continue
                read += 1
                streak = 0
                if closed(rows[idx]["title"], rows[idx]["body"]) or expired_title(rows[idx]["title"], day):
                    excluded += 1
                    score = 0
                if score >= .25:
                    candidates.append((score, idx))
                send("read", [idx, score, rows[idx]["title"][:90]] if score >= .25 else [idx, 0])
        finally:
            for f in pending:
                f.cancel()

    shortlist = sorted(candidates, key=lambda x: (-x[0], x[1]))[:40]
    send("detail", [idx for score, idx in shortlist])

    def check(idx):
        row = rows[idx]
        raw = api.extract(row, profile)
        if needs_retry(row, raw, day):
            raw = merge_retry(row, raw, api.extract(row, profile))
        return card_for(api, row, profile, raw, day)

    kept = errors = 0
    shown = []
    with ThreadPoolExecutor(6) as pool:
        details = {pool.submit(check, i): (s, i) for s, i in shortlist}
        try:
            for future in as_completed(details):
                score, idx = details[future]
                try:
                    card = future.result()
                except (ApiError, KeyError, IndexError, TypeError, ValueError, AttributeError):
                    errors += 1
                    send("skip", idx)
                    continue
                if card is None:
                    excluded += 1
                    send("skip", idx)
                    continue
                if any(same_notice(card, other) for other in shown):
                    excluded += 1
                    send("skip", idx)
                    continue
                shown.append(card)
                kept += 1
                # 主な業務の一部しか合わないものは「可能性あり」の段に下げる。
                send("card", dict(card, id=idx, score=min(score, .49) if card["fit"] == "part" else score))
        finally:
            for future in details:
                future.cancel()
    send("done", dict(read=read, kept=kept, excluded=excluded, failed=failed, detailErrors=errors,
                      overflow=len(candidates) - len(shortlist), seconds=round(time.monotonic() - start, 1),
                      **api.tokens))

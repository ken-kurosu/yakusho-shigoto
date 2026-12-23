import csv
import io
import json
import os
import time
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

import app
import gemini
import notices
import search

DAY = date(2026, 12, 23)
ROW = dict(title="撮影", org="架空市", body="撮影業務", category="役務",
           url="https://example.org/a", pref=1)
PROFILE = {"company": "撮影", "license": "", "location": ""}


class Notices(unittest.TestCase):
    def test_nfkc_duplicates(self):
        first = dict(ROW, body="Ａ 社")
        same_body = dict(ROW, body="A社", title="別名", url="")
        same_link = dict(ROW, body="別の本文")
        other = dict(ROW, org="別の市", body="A 社", url="")
        rows = [first, same_body, same_link, other]
        self.assertEqual(notices.prepare(rows), [first, other])

    def test_empty_and_construction(self):
        rows = [dict(ROW, title=x, body="", url="") for x in ["A", "B"]]
        rows.append(dict(ROW, category="工事"))
        self.assertEqual(notices.prepare(rows), rows[:2])
        self.assertEqual(notices.prepare(rows, True), rows)

    def test_portal_merge(self):
        portal = "https://www.p-portal.go.jp/pps-web-biz/UAA01/OAA0101"
        number = "0000000000000638074"
        thin = dict(ROW, org="架空省", title="「春の見本市 in 架空」会場設営業務", url=portal,
                    body="調達案件番号" + number + "調達種別")
        full = dict(ROW, org="架空省架空局", title="index-1.pdf", url="https://example.org/1.pdf",
                    body="入札公告 件名「春の見本市in架空」会場設営業務 " + "参加資格の説明。" * 40)
        self.assertEqual(notices.prepare([thin, full]), [dict(full, number=number)])
        # 都道府県が違う、または同名が複数あるときはまとめない。
        self.assertEqual(len(notices.prepare([thin, dict(full, pref=2)])), 2)
        twin = dict(full, url="https://example.org/2.pdf", body=full["body"] + "別の公告")
        self.assertEqual(len(notices.prepare([thin, full, twin])), 3)

    @patch("notices.download", side_effect=[(1000, []), (1, ["a"]), (1, ["b"])])
    def test_split(self, mock):
        self.assertEqual(notices.window(1, DAY-notices.DAY, DAY), ["a", "b"])
        self.assertEqual(mock.call_count, 3)

    @patch("notices.window", return_value=[])
    def test_incremental(self, mock):
        with tempfile.TemporaryDirectory(dir=notices.ROOT) as temp, patch.object(notices, "ROOT", Path(temp)):
            notices.fetch(DAY)
            self.assertEqual(mock.call_count, 94)
            notices.fetch(DAY, refresh=True)
            self.assertEqual(mock.call_count, 94)
            tomorrow = DAY + notices.DAY
            mock.reset_mock()
            notices.fetch(tomorrow)
            self.assertEqual(mock.call_count, 47)
            self.assertTrue(all(c.args[1:] == (tomorrow, tomorrow) for c in mock.call_args_list))
            os.utime(Path(temp) / "data" / f"{tomorrow}.json", (1, 1))
            notices.fetch(tomorrow, refresh=True)
            self.assertEqual(mock.call_count, 94)


class Evidence(unittest.TestCase):
    def test_dates(self):
        for value in ("令和 ８ 年１２月２３日", "2026-12-23", "２０２６／１２／２３", "R8.12.23"):
            self.assertEqual(search.parse_date(value), DAY)
        self.assertEqual(search.parse_date("令和元年5月1日"), date(2019, 5, 1))
        self.assertEqual(search.parse_date("締切日時 2026.12.23 17:00まで"), DAY)
        for invalid in ("12月23日", "2026年13月1日", "令和9年2月29日"):
            self.assertIsNone(search.parse_date(invalid))

    def test_exclusions(self):
        for title in ("落札結果", "契約の結果", "入札中止", "資料閲覧のみ", "入札の取消し"):
            self.assertTrue(search.closed(title, ""))
        self.assertFalse(search.closed("事務委託", "適切な応募がなければ入札中止の可能性があります"))
        self.assertTrue(search.expired_title("【令和8年12月21日申込締切】企画運営", DAY))
        self.assertFalse(search.expired_title("【質問提出期限 令和8年12月20日】", DAY))

    def make(self, source, raw, score=1, profile=PROFILE):
        api = MagicMock()
        api.decide.side_effect = lambda body, q: {key: score for key in q}
        return search.card_for(api, dict(ROW, body=source), profile, raw, DAY)

    def test_closing_date(self):
        for number, expired in [(22, True), (23, True), (24, False)]:
            d = f"令和8年12月{number}日"
            s = "参加申込期限 " + d
            raw = dict(deadline=d, kind="参加申込", dateQuote=s)
            card = self.make(s, raw)
            self.assertEqual(card is None, expired)
        card = self.make("入札 公開終了日令和9年2月3日",
                         dict(deadline="令和9年2月3日", kind="公開終了日", dateQuote="公開終了日令和9年2月3日"))
        self.assertFalse(card["deadline"])

    def test_finished_notice(self):
        body = "見積合せ 件名:架空展の印刷 見積書提出者数:2者 契約の相手方:株式会社架空 契約金額:金 2,038,850円"
        self.assertTrue(search.closed("架空展の印刷", body))
        self.assertFalse(search.closed("架空展の印刷", "落札者は契約金額の内訳書を提出すること。"))
        self.assertTrue(search.opened("開札日時 令和 8年 12月 16日 (水)", DAY))
        self.assertFalse(search.opened("開札日時 令和8年12月16日 開札日 令和9年1月8日", DAY))
        self.assertFalse(search.opened("開札は後日通知する", DAY))
        body = "申 請 期 限 令 和 8 年 12 月 9 日 (水)"
        raw = dict(deadline="令和8年12月9日", kind="申請期限", dateQuote="別の行と混ざった引用")
        self.assertIsNone(self.make(body, raw))

    def test_no_inference(self):
        raw = dict(status="free", quote="登録は不要", qualification="登録不要", budget="10万円",
                   budgetQuote="上限10万円", deadline="令和8年12月21日", kind="参加申込")
        card = self.make("説明書を参照", raw)
        self.assertEqual(card["quote"], "")
        self.assertEqual(card["status"], "unknown")
        self.assertFalse(card["deadline"])
        self.assertEqual(card["budget"], search.MISSING)
        self.assertEqual(card["qualification"], search.MISSING)
        self.assertTrue(card["titleOnly"])

    def test_independent_verification(self):
        quote = "業者登録の有無は、問いません。"
        raw = dict(status="free", quote=quote, qualification=quote, budget="10万円", budgetQuote="上限10万円")
        body = quote + "上限 10万円"
        card = self.make(body, raw, .79)
        self.assertEqual(card["status"], "unknown")
        self.assertCountEqual(card["warnings"], ["qualification", "budget"])
        card = self.make(body, raw, .8)
        self.assertEqual(card["status"], "free")
        self.assertIn(card["budgetQuote"], body)
        self.assertIn(card["quote"], body)

    def test_register_is_consistent(self):
        quote = "全省庁統一資格の「役務の提供等」でA、B又はCの等級に格付けされている者であること。"
        raw = dict(status="unknown", quote=quote, qualification=quote, why="保有状況が不明")
        self.assertEqual(self.make(quote, raw)["status"], "register")
        self.assertEqual(self.make(quote, raw, profile=dict(PROFILE, license="全省庁統一資格 B"))["status"], "unknown")
        vague = "入札参加資格の詳細は添付ファイルをご参照ください。"
        self.assertEqual(self.make(vague, dict(raw, quote=vague, qualification=vague))["status"], "unknown")

    def test_suspension_is_not_registration(self):
        quote = "架空区競争入札参加有資格者指名停止措置要綱による指名停止を受けていないこと。"
        raw = dict(status="register", quote=quote, qualification=quote)
        self.assertEqual(self.make(quote, raw)["status"], "unknown")

    def test_record_requires_source(self):
        text = "過去3年間に同種業務を受託した実績があること。"
        self.assertEqual(self.make(text, dict(record=text))["record"], text)
        self.assertEqual(self.make("実績は問わない", dict(record=text))["record"], "")

    def test_retry_only_fills_gaps(self):
        body = "参加申込期限 令和9年1月22日 17時まで。" + "業者登録の有無は、問いません。" + "説明。" * 40
        row = dict(ROW, body=body)
        good = dict(deadline="令和9年1月22日", kind="参加申込", dateQuote="参加申込期限 令和9年1月22日",
                    quote="業者登録の有無は、問いません。", status="free")
        self.assertFalse(search.needs_retry(row, good, DAY))
        self.assertTrue(search.needs_retry(row, dict(good, deadline=""), DAY))
        merged = search.merge_retry(row, dict(good, deadline="", title="1回目"), dict(good, title="2回目"))
        self.assertEqual((merged["deadline"], merged["title"]), ("令和9年1月22日", "1回目"))
        self.assertEqual(search.merge_retry(row, good, dict(good, deadline="令和9年9月9日")), good)

    def test_table_deadline_and_budget(self):
        body = "予定価格(税抜き) 2,870,000円 入札期間締切日時 2026.12.24 17:00まで 開札日 2026.12.25"
        card = self.make(body, dict(deadline="2026.12.24", kind="入札期間締切日時",
                                    dateQuote="入札期間締切日時 2026.12.24 17:00まで",
                                    budget="2,870,000円(税抜)", budgetQuote="予定価格(税抜き) 2,870,000円"))
        self.assertEqual((card["deadline"], card["budget"]), ("2026-12-24", "2,870,000円(税抜)"))
        body = "入札期限及び場所 令和9年2月26日 11時00分 開札日時 令和9年2月26日 11時10分"
        raw = dict(deadline="令和9年2月26日", dateQuote="入札期限及び場所 令和9年2月26日")
        self.assertEqual(self.make(body, dict(raw, kind="入札期限（開札同日）"))["deadline"], "2027-02-26")
        self.assertFalse(self.make(body, dict(raw, kind="開札日時"))["deadline"])

    def test_other_business_and_other_document(self):
        self.assertIsNone(self.make("本文", dict(fit="none")))
        text = "公告内容入札説明書のとおり。"
        card = self.make(text, dict(status="unknown", quote=text, qualification=text))
        self.assertEqual((card["quote"], card["status"]), ("", "unknown"))
        self.assertIn("別の資料", card["why"])

    def test_possible_closed_is_shown(self):
        card = self.make("現地確認に参加した者に限る。", dict(deadline="令和8年12月18日", kind="必須の現地確認の申込期限", dateQuote="本文にない文"))
        self.assertIn("終わっている可能性", card["caution"])
        self.assertEqual(card["warnings"], ["deadline"])

    def test_same_notice(self):
        a = dict(pref=1, deadline="2027-01-12", title="架空合同庁舎清掃業務", url="https://www.p-portal.go.jp/x")
        b = dict(a, title="令和9年度架空合同庁舎清掃業務", url="https://example.org/a")
        self.assertTrue(search.same_notice(a, b))
        self.assertFalse(search.same_notice(a, dict(b, deadline="2027-01-13")))
        self.assertFalse(search.same_notice(a, dict(b, url=a["url"])))

    def test_mismatch(self):
        quote = "道内に本店を置くこと。"
        card = self.make(quote, dict(status="mismatch", quote=quote, why="本店所在地"),
                         profile=dict(PROFILE, location="大阪府"))
        self.assertEqual(card["status"], "mismatch")

    def test_demo(self):
        for name in app.DEMO["demos"]:
            d = app.demo_data(name)
            self.assertEqual(len(set(d["order"])), len(d["start"]["prefs"]))
            self.assertEqual(len(d["cards"]), d["done"]["kept"])
            for c in d["cards"]:
                self.assertNotIn("body", c)
                self.assertTrue(c["status"] == "unknown" or c["quote"])
                self.assertEqual(c["pref"], d["start"]["prefs"][c["id"]])
                self.assertNotRegex(json.dumps(c, ensure_ascii=False), r'@|\b0\d{1,3}-\d{2,4}-\d{4}\b')


class Transport(unittest.TestCase):
    def test_csv(self):
        blob = app.to_csv([["=1+1", "+x", "-4", "@x", "\t＝式", "通常,の文字"]])
        self.assertTrue(blob.startswith(b"\xef\xbb\xbf"))
        row = next(csv.reader(io.StringIO(blob.decode("utf-8-sig"))))
        self.assertTrue(all(c.startswith("'") for c in row[:5]))
        self.assertEqual(row[-1], "通常,の文字")

    def test_escape(self):
        value = '</script><img src=x onerror="alert(1)">\n\nevent: done'
        stream = app.event("card", value).decode()
        self.assertNotIn("<", stream)
        self.assertEqual(json.loads(stream.splitlines()[1][6:]), value)
        self.assertNotIn("innerHTML", (notices.ROOT / "index.html").read_text(encoding="utf8"))
        for link in ("javascript:void(0)", "data:,a", "//example.org", "https://[", "http:///bad"):
            self.assertEqual(search.safe_url(link), "")
        self.assertEqual(search.safe_url(ROW["url"]), ROW["url"])
        self.assertEqual(search.safe_url("https://example.jphttps://example.jp/a"), "https://example.jp/a")

    @patch("gemini.time.sleep")
    @patch("gemini.http.client.HTTPSConnection")
    def test_retry(self, conn, sleep):
        conn.return_value.getresponse.side_effect = [MagicMock(status=x, read=lambda: b"{}")
                                                    for x in [429, 500, 503, 200]]
        self.assertEqual(gemini.Gemini("dummy").request("test", {}), {})
        self.assertEqual(sleep.call_count, 3)

    @patch("gemini.http.client.HTTPSConnection")
    def test_key_not_in_error(self, conn):
        secret = "do-not-echo"
        conn.return_value.getresponse.return_value = MagicMock(status=403, read=lambda: secret.encode())
        with patch.dict(os.environ, GEMINI_API_KEY=secret), patch("sys.stdout", new_callable=io.StringIO) as out:
            with self.assertRaises(gemini.ApiError) as e:
                gemini.Gemini(app.get_key()).request("test", {})
            self.assertNotIn(secret, str(e.exception) + out.getvalue())
            self.assertNotIn(secret, conn.return_value.request.call_args.args[1])

    @patch("search.Gemini")
    def test_outage_stops_early(self, backend):
        api, calls = backend.return_value, []

        def score(row, company):
            calls.append(1)
            time.sleep(.001)
            if row["n"] >= 100:
                raise gemini.ApiError(429)
            return 0
        api.score.side_effect = score
        # 読む順番は散らばるので、先に少し成功してから失敗が続く並びにする。
        order = sorted(range(2000), key=lambda i: (i * 2654435761) % 2**32)
        rows = [None] * 2000
        for n, i in enumerate(order):
            rows[i] = dict(ROW, n=n)
        with self.assertRaises(gemini.ApiError) as e:
            search.run("test", rows, PROFILE, DAY, lambda k, v: None)
        self.assertEqual(e.exception.status, 429)
        self.assertLess(len(calls), 600)

    @patch("search.Gemini")
    def test_priority_and_limit(self, backend):
        api = backend.return_value
        api.tokens = {}
        api.score.side_effect = lambda row, company: row["score"]
        api.extract.return_value = {}
        records = []
        rows = [dict(ROW, score=s) for s in [.24] + [.25]*4 + [.5]*38]
        search.run("test", rows, PROFILE, DAY, lambda k, v: records.append((k,v)))
        cards = [v for k, v in records if k == "card"]
        self.assertEqual(len(cards), 40)
        self.assertEqual(sum(c["score"] < .5 for c in cards), 2)
        self.assertEqual(records[-1][1]["overflow"], 2)


if __name__ == "__main__":
    unittest.main()

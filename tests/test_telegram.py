"""The Telegram bot (phase 9), offline: a fake Telegram and a fake API. Nothing leaves the machine (the network guard
of conftest.py stays on), and the real Telegram client is driven through a fake opener."""
import io
import json
import logging
import urllib.error

import pytest

from cv_rag.api.client import ApiFailed
from cv_rag.services.telegram import LIMIT, SAY, Bot, BotRefused, TelegramAPI, TelegramFailed, from_settings, plain
from cv_rag.settings import SecretMissing, Settings

TOKEN = "123456789:" + "Ab_-" * 9
ME, STRANGER = 111, 999
ANSWER = {"answer": "**Lina Haddad** and **Tamar Klein** know Kubernetes [1] [3].", "route": "chat",
          "hits": [{"id": "cand-004#2", "doc_id": "cand-004", "source": "cand-004.md", "section": "Skills", "meta": {"name": "Lina Haddad"}},
                   {"id": "cand-004#3", "doc_id": "cand-004", "source": "cand-004.md", "section": "Experience", "meta": {"name": "Lina Haddad"}},
                   {"id": "cand-009#2", "doc_id": "cand-009", "source": "cand-009.md", "section": "Skills", "meta": {"name": "Tamar Klein"}}]}


class FakeTelegram:
    def __init__(self, *batches):
        self.batches, self.sent, self.typed, self.offsets = list(batches), [], [], []

    def get_updates(self, offset, wait=30):
        self.offsets.append(offset)
        batch = self.batches.pop(0) if self.batches else []
        if isinstance(batch, Exception):
            raise batch
        return batch

    def send(self, chat_id, text):
        self.sent.append((chat_id, text))

    def typing(self, chat_id):
        self.typed.append(chat_id)


class FakeAPI:
    """The HTTP API, as ApiClient.chat answers: a dict, or ApiFailed."""

    def __init__(self, *replies):
        self.replies, self.asked, self.talks = list(replies), [], []

    def chat(self, question, turns=(), conversation=None):
        self.asked.append((question, [dict(t) for t in turns]))
        self.talks.append(conversation)            # the id the bot made up for this talk
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def message(text="Who knows Kubernetes?", user=ME, chat=None, kind="private", update_id=1, is_bot=False, key="message"):
    return {"update_id": update_id, key: {"message_id": 5, "from": {"id": user, "is_bot": is_bot, "first_name": "X"},
                                          "chat": {"id": user if chat is None else chat, "type": kind}, "text": text}}


def bot_with(*replies, batches=()):
    telegram, api = FakeTelegram(*batches), FakeAPI(*replies)
    return Bot(telegram, api, [ME], sleep=lambda s: None), telegram, api


# ---------------------------------------------------------------- who is answered
def test_a_stranger_a_group_a_bot_and_an_edit_get_nothing_at_all():
    updates = [message(user=STRANGER, update_id=1), message(chat=-100, kind="group", update_id=2),
               message(chat=-200, kind="supergroup", update_id=3), message(is_bot=True, update_id=4),
               message(key="edited_message", update_id=5), message(chat=ME + 1, update_id=6),     # not the user's own chat
               {"update_id": 7, "channel_post": {"chat": {"id": -300, "type": "channel"}, "text": "hi"}}, {"update_id": 8}, "junk"]
    bot, telegram, api = bot_with(batches=[updates])
    bot.run(rounds=1)
    assert telegram.sent == [] and telegram.typed == [] and api.asked == [] and bot.ignored == len(updates)


def test_an_empty_list_refuses_to_start():
    with pytest.raises(BotRefused):
        Bot(FakeTelegram(), FakeAPI(), [])
    with pytest.raises(BotRefused, match="CV_RAG_TELEGRAM_USERS is empty"):
        from_settings(Settings(telegram_users=" , "))
    with pytest.raises(BotRefused) as refused:
        from_settings(Settings(telegram_users="111,not-an-id"))
    assert "entry 2" in str(refused.value) and "not-an-id" not in str(refused.value)


# ---------------------------------------------------------------- what is answered
def test_a_listed_user_gets_plain_text_and_the_passages_it_cites():
    bot, telegram, api = bot_with(ANSWER, batches=[[message()]])
    bot.run(rounds=1)
    assert api.asked == [("Who knows Kubernetes?", [])] and telegram.typed == [ME]
    assert telegram.sent == [(ME, "Lina Haddad and Tamar Klein know Kubernetes [1] [3].\n\nSources:\n"
                                  "[1] Lina Haddad · cand-004.md › Skills\n[3] Tamar Klein · cand-009.md › Skills")]
    assert bot.answered == 1


def test_a_follow_up_keeps_its_memory_and_new_forgets_it():
    batches = [[message("Who knows Kubernetes?", update_id=1), message("Show me her CV", update_id=2),
                message("/new", update_id=3), message("Who knows Go?", update_id=4)]]
    bot, telegram, api = bot_with(ANSWER, ANSWER, ANSWER, batches=batches)
    bot.run(rounds=1)
    first = {"question": "Who knows Kubernetes?", "answer": ANSWER["answer"], "cited": ["cand-004#2", "cand-004#3", "cand-009#2"]}
    assert api.asked == [("Who knows Kubernetes?", []),
                         ("Show me her CV", [first]),            # the API's answer, not the cut text sent to Telegram
                         ("Who knows Go?", [])]
    assert telegram.sent[2] == (ME, SAY["new"])


def test_commands_text_only_and_a_question_that_is_too_long():
    batches = [[message("/start", update_id=1), message("/help@cv_bot", update_id=2), message("", update_id=3),
                message("x" * 8001, update_id=4), {"update_id": 5, "message": {**message()["message"], "text": None}}]]
    bot, telegram, api = bot_with(batches=batches)
    bot.run(rounds=1)
    assert [text for _, text in telegram.sent] == [SAY["start"], SAY["start"], SAY["text_only"], SAY["too_long"], SAY["text_only"]]
    assert api.asked == []


def test_an_error_sends_one_fixed_sentence_never_its_text(caplog):
    secret = "Lina Haddad's CV says: ten years at Orbit"
    cases = [(ApiFailed(f"The API answered 500: {secret}", 500), SAY["error"]),
             (ApiFailed(f"The API answered 429: {secret}", 429), SAY["limit"]),
             (ApiFailed(f"The API answered 503: {secret}", 503), SAY["busy"]),
             (ApiFailed(f"The API answered 401: {secret}", 401), SAY["key"]),
             (ApiFailed(f"cannot be reached: {secret}"), SAY["unreachable"]),
             (RuntimeError(secret), SAY["error"])]
    caplog.set_level(logging.DEBUG)
    for error, said in cases:
        bot, telegram, _ = bot_with(error, batches=[[message()]])
        bot.run(rounds=1)
        assert telegram.sent == [(ME, said)] and bot.failed == 1 and bot.talks[ME].turns == []
    assert "Lina" not in caplog.text and "Orbit" not in caplog.text and "Kubernetes" not in caplog.text


def test_an_update_is_never_answered_twice_and_a_bad_one_does_not_stop_the_bot():
    class Broken(FakeTelegram):
        def typing(self, chat_id):
            raise TelegramFailed("sendChatAction: error 400")              # a courtesy that failed: the answer still goes

    telegram = Broken([message(update_id=10), message(update_id=11)], [message(update_id=12)])
    bot = Bot(telegram, FakeAPI(ANSWER, ValueError("bad"), ANSWER), [ME], sleep=lambda s: None)
    bot.run(rounds=3)
    assert telegram.offsets == [None, 12, 13] and len(telegram.sent) == 3 and bot.answered == 2 and bot.failed == 1


def test_plain_text_drops_markdown_escapes_and_direction_tricks():
    assert plain("**A** &lt;b&gt; `x` ‮evil\x07 [9]", []) == "A <b> x evil [9]"     # [9] cites nothing that exists
    long = plain("a line of text\n" * 1000, [])
    assert len(long) <= LIMIT and long.endswith("(cut here: the answer is longer than one Telegram message)")
    assert long.split("\n")[-2] == "a line of text"                                   # cut at a line, not inside one
    assert plain(None, []) == "(no answer)"


# ---------------------------------------------------------------- the real client, through a fake opener
class Opener:
    """Stands in for urllib.request.urlopen: records each request and answers from a queue."""

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []

    def __call__(self, request, timeout=None):
        self.requests.append((request.full_url, request.get_method(), json.loads(request.data), timeout))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return io.BytesIO(json.dumps(reply).encode())


def test_the_client_sends_json_over_https_with_no_parse_mode_and_no_preview():
    opener = Opener({"ok": True, "result": {}}, {"ok": True, "result": []}, {"ok": True, "result": [{"update_id": 3}]})
    api = TelegramAPI(TOKEN, opener=opener)
    api.send(ME, "hello")
    assert api.get_updates(None) == [] and api.get_updates(7, wait=5) == [{"update_id": 3}]
    (url, method, body, _), (_, _, first, wait1), (_, _, later, wait2) = opener.requests
    assert url == f"https://api.telegram.org/bot{TOKEN}/sendMessage" and method == "POST"
    assert body == {"chat_id": ME, "text": "hello", "link_preview_options": {"is_disabled": True}}       # no parse_mode
    assert first == {"timeout": 30, "allowed_updates": ["message"]} and later["offset"] == 7 and wait1 > 30 and wait2 > 5
    assert TOKEN not in repr(api)
    for bad in ("", "123:short", "not a token at all"):
        with pytest.raises(BotRefused):
            TelegramAPI(bad)
    with pytest.raises(BotRefused):
        TelegramAPI(TOKEN, base="http://api.telegram.org")


def test_no_token_in_any_error_or_log(caplog):
    url = f"https://api.telegram.org/bot{TOKEN}/getUpdates"

    def refused():
        return urllib.error.HTTPError(url, 401, "Unauthorized", {}, io.BytesIO(b'{"ok": false, "error_code": 401, "description": "Unauthorized"}'))

    def flood():
        return urllib.error.HTTPError(url, 429, "Too Many", {}, io.BytesIO(b'{"ok": false, "error_code": 429, "parameters": {"retry_after": 7}}'))

    def down():
        return urllib.error.URLError(f"cannot open {url}")
    broken = urllib.error.HTTPError(url, 502, "Bad Gateway", {}, io.BytesIO(b"<html>not json</html>"))
    errors = []
    for failure in (refused(), flood(), broken, down(), {"ok": False, "error_code": 400, "description": f"bad {url}"}):
        with pytest.raises(TelegramFailed) as caught:
            TelegramAPI(TOKEN, opener=Opener(failure)).get_updates(None)
        errors.append(caught.value)
        assert TOKEN not in str(caught.value) and caught.value.__context__ is None and caught.value.__cause__ is None
    assert [str(e) for e in errors] == ["getUpdates: error 401", "getUpdates: error 429", "getUpdates: error 502",
                                        "getUpdates: URLError", "getUpdates: error 400"]
    assert errors[1].retry_after == 7
    caplog.set_level(logging.DEBUG)
    slept = []
    bot = Bot(TelegramAPI(TOKEN, opener=Opener(down(), refused(), flood())), FakeAPI(), [ME], sleep=slept.append)
    bot.run(rounds=3)
    assert slept == [1, 2, 7] and TOKEN not in caplog.text and "bot1234" not in caplog.text


# ---------------------------------------------------------------- starting from the settings
def test_the_bot_starts_only_when_everything_is_set(tmp_path):
    token_file = tmp_path / "telegram_token"
    token_file.write_text(TOKEN + "\n")
    ready = dict(telegram_users="111, 222", telegram_token_file=str(token_file), api_url="http://127.0.0.1:8000",
                 telegram_api_key="a-key")
    opener = Opener({"ok": True, "result": {"username": "cv_rag_bot", "is_bot": True}})
    bot, name = from_settings(Settings(**ready), opener=opener)
    assert name == "cv_rag_bot" and bot.allowed == {111, 222} and opener.requests[0][0].endswith("/getMe")
    for missing, says in (("telegram_token_file", "CV_RAG_TELEGRAM_TOKEN_FILE"), ("api_url", "CV_RAG_API_URL"),
                          ("telegram_api_key", "CV_RAG_TELEGRAM_API_KEY")):
        with pytest.raises(BotRefused, match=says):
            from_settings(Settings(**{**ready, missing: None if missing == "telegram_api_key" else ""}), opener=Opener())
    with pytest.raises(SecretMissing, match="@BotFather"):
        from_settings(Settings(**{**ready, "telegram_token_file": str(tmp_path / "nothing")}), opener=Opener())
    token_file.write_text("my token is " + TOKEN)
    with pytest.raises(BotRefused) as refused:
        from_settings(Settings(**ready), opener=Opener())
    assert TOKEN not in str(refused.value)


def test_the_command_refuses_to_start_with_no_users(capsys):
    from cv_rag.__main__ import main
    with pytest.raises(SystemExit) as stopped:
        main(["bot"])
    assert stopped.value.code == 2 and "CV_RAG_TELEGRAM_USERS is empty" in capsys.readouterr().out


# ---------------------------------------------------------------- what the review found (phase 9)
def test_an_address_hidden_in_html_entities_or_a_bare_domain_never_becomes_a_link():
    hits = [{"doc_id": "cand-004", "source": "cand-004.md", "section": "Experience", "meta": {"name": "Lina Haddad"},
             "text": "Built a Node.js service for acme.io, see https://acme.io/case"}]
    answer = ("Read https&#58;//evil.example/c?d=Hadi+Zoabi and www&#46;evil.example, or evil.com/x?d=1 and "
              "hadi-zoabi.evil.com; double: https&amp;#58;//evil.org/y. Allowed: Node.js, acme.io and https://acme.io/case [1].")
    text = plain(answer, hits)
    assert "https://evil" not in text and "www.evil" not in text and "evil.com" not in text and "evil.example/" not in text
    assert "evil[.]com/x?d=1" in text and "hadi-zoabi.evil[.]com" in text and "https&#58;//evil[.]org/y" in text
    assert "Node.js, acme.io and https://acme.io/case [1]" in text                     # what a passage holds stays
    assert text.endswith("Sources:\n[1] Lina Haddad · cand-004.md › Experience")
    assert plain("[" + "9" * 5000 + "] and [2]", []) .startswith("[999")                 # a huge number is no citation


def test_a_reply_telegram_refuses_for_a_moment_is_sent_again_and_one_never_sent_is_not_remembered():
    class Flaky(FakeTelegram):
        def __init__(self, *batches, failures=()):
            super().__init__(*batches)
            self.failures = list(failures)

        def send(self, chat_id, text):
            if self.failures:
                raise self.failures.pop(0)
            super().send(chat_id, text)

    slept = []
    telegram = Flaky([message()], failures=[TelegramFailed("sendMessage: error 429", 3, 429), TelegramFailed("sendMessage: error 502", None, 502)])
    bot = Bot(telegram, FakeAPI(ANSWER), [ME], sleep=slept.append)
    bot.run(rounds=1)
    assert len(telegram.sent) == 1 and slept == [3, 2] and bot.answered == 1 and [t["question"] for t in bot.talks[ME].turns] == ["Who knows Kubernetes?"]
    refused = Flaky([message()], failures=[TelegramFailed("sendMessage: error 400", None, 400)])
    bot = Bot(refused, FakeAPI(ANSWER), [ME], sleep=slept.append)
    bot.run(rounds=1)
    assert refused.sent == [] and bot.unsent == 1 and bot.answered == 0 and bot.talks[ME].turns == []   # not part of the talk


def test_stopping_tells_telegram_what_was_answered():
    class Stopped(FakeTelegram):
        def get_updates(self, offset, wait=30):
            if len(self.offsets) == 1:
                self.offsets.append(offset)
                raise KeyboardInterrupt
            return super().get_updates(offset, wait)

    telegram = Stopped([message(update_id=5)])
    bot = Bot(telegram, FakeAPI(ANSWER), [ME], sleep=lambda s: None)
    with pytest.raises(KeyboardInterrupt):
        bot.run()
    assert telegram.offsets == [None, 6, 6] and len(telegram.sent) == 1          # the last call confirms update 5

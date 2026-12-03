"""A Telegram bot for the HR user: questions in, answers out, through the HTTP API.

  who       only the user ids in CV_RAG_TELEGRAM_USERS, and only in a private chat with the bot. Anyone else gets
            nothing at all, not even "not allowed": that would tell a stranger that the bot answers somebody. With
            the list empty the bot does not start.
  how       long polling (getUpdates) over HTTPS with the standard library: no server of ours is reachable from
            outside, and no package is added. It asks the HTTP API (/api/v1/chat) with its own key, because
            only one program may open the index, and the API is that program. The API's key check, rate limit and
            daily LLM budget apply to the bot as to any client.
  replies   plain text: no parse mode, so a CV cannot turn into formatting or a link that hides where it goes. Link
            previews off. Telegram links bare addresses itself, so an address or domain that no retrieved passage
            contains is defanged, after the HTML escapes are undone (once). At most 4000 characters, cut at a line.
            Under the answer, the passages it cites. A reply Telegram refused for a moment is tried again; one that
            never arrived is counted, and its question is not kept in the conversation.
  memory    per chat, in this process: the earlier turns (each question, the API's answer and the ids of the
            passages behind it), as the demo keeps them, so "and what about Lior?" follows a shortlist. /new forgets
            them; a restart too.
  the token read from a file (CV_RAG_TELEGRAM_TOKEN_FILE). Telegram puts it in every URL, so nothing that can hold
            the URL is ever logged, raised or sent: a failure is named by its type and Telegram's error code only.
  errors    a user only ever gets one of a few fixed sentences, never an exception's text.
  leaves    every question and every answer passes through Telegram's servers. So the bot is off unless started.
"""
from __future__ import annotations

import html
import http.client
import json
import logging
import re
import time
import unicodedata
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field

from ..api.client import CHAT_QUESTION as QUESTION, HISTORY, ApiClient, ApiFailed
from ..policy import sanitize_answer

log = logging.getLogger("cv_rag.telegram")

BASE = "https://api.telegram.org"
LIMIT = 4000                            # Telegram takes 4096 characters; the rest is room for the note that it was cut
TOKEN = re.compile(r"\d{5,20}:[A-Za-z0-9_-]{30,64}")
SOURCES = 12                            # cited passages listed under an answer, at most
SEND_TRIES = 3                          # a reply Telegram refused for a moment (429, 5xx, the network) is tried again
BIDI = re.compile("[‪-‮⁦-⁩]")       # characters that reverse how the text around them is shown
# Telegram turns a bare domain into a link ("evil.com/c?d=…", "names.evil.com"), which a Markdown page does not.
DOMAIN = re.compile(r"(?<![\w.-])((?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,24})(?![\w-])", re.I)

SAY = {
    "start": "Ask me about the candidates' CVs, for example:\n"
             "Who knows Kubernetes?\nShow me Lina Haddad's CV\nWho fits JOB-ML-01?\n\n/new starts a new conversation.",
    "new": "A new conversation: the earlier questions are forgotten.",
    "text_only": "I answer text messages only.",
    "too_long": f"A question can have at most {QUESTION} characters.",
    "busy": "The assistant is busy, or the CVs are being updated. Please try again in a minute.",
    "chat_off": "The assistant's server has no LLM that can hold a chat. Its administrator has to set CV_RAG_LLM=openai.",
    "limit": "Too many questions for now. Please try again later.",
    "key": "The assistant does not accept the bot's key. Its administrator has to check it.",
    "unreachable": "The assistant cannot be reached right now. Please try again later.",
    "error": "Something went wrong, and the question was not answered. Please try again.",
}


class BotRefused(ValueError):
    """The bot cannot start as configured. The message says which setting, never a value."""


class TelegramFailed(RuntimeError):
    """A call to Telegram failed. The message names the method and the error, never a URL (the URL holds the token)."""

    def __init__(self, message: str, retry_after: int | None = None, code: int | None = None):
        super().__init__(message)
        self.retry_after, self.code = retry_after, code       # code: Telegram's error code; None when it gave none


class TelegramAPI:
    """The three calls the bot needs, over HTTPS. `opener` is urllib.request.urlopen; tests hand in a fake one."""

    def __init__(self, token: str, base: str = BASE, timeout: float = 15, opener=None):
        if not TOKEN.fullmatch(token or ""):
            raise BotRefused("The token file does not hold a Telegram bot token (digits, a colon, then letters).")
        if not base.startswith("https://"):
            raise BotRefused("Telegram is reached over https:// only.")
        self.__url = f"{base.rstrip('/')}/bot{token}/"         # holds the token: never logged, raised or shown by repr()
        self.timeout, self.opener = timeout, opener or urllib.request.urlopen

    def __repr__(self) -> str:
        return "TelegramAPI(token hidden)"

    def call(self, method: str, body: dict, timeout: float | None = None):
        request = urllib.request.Request(self.__url + method, data=json.dumps(body).encode(), method="POST",
                                         headers={"Content-Type": "application/json"})
        data, failure = None, None
        try:
            with self.opener(request, timeout=timeout or self.timeout) as reply:      # noqa: S310  (https only: checked above)
                data = json.load(reply)
        except urllib.error.HTTPError as e:           # Telegram answered with an error: its JSON says which
            try:
                data = json.load(e)
            except Exception:  # noqa: BLE001
                data = {"ok": False, "error_code": e.code}
            finally:
                e.close()
        except (OSError, ValueError, http.client.HTTPException) as e:
            failure = type(e).__name__
        if failure:                                   # outside the except block: the error, and the URL it holds, is gone
            raise TelegramFailed(f"{method}: {failure}")
        if not isinstance(data, dict) or data.get("ok") is not True:
            data = data if isinstance(data, dict) else {}
            retry = (data.get("parameters") or {}).get("retry_after") if isinstance(data.get("parameters"), dict) else None
            code = data.get("error_code") if isinstance(data.get("error_code"), int) else None
            raise TelegramFailed(f"{method}: error {code or 'unknown'}", retry if isinstance(retry, int) else None, code)
        return data.get("result")

    def get_updates(self, offset: int | None, wait: int = 30) -> list:
        """New messages, waiting up to `wait` seconds for one. Everything below `offset` is confirmed, and forgotten
        by Telegram: an update is never handed out twice once a later call has been made."""
        body = {"timeout": wait, "allowed_updates": ["message"]}
        if offset is not None:
            body["offset"] = offset
        result = self.call("getUpdates", body, timeout=wait + 15)
        return result if isinstance(result, list) else []

    def send(self, chat_id: int, text: str) -> None:
        """Plain text: no parse_mode, so nothing in it is read as formatting. No link preview."""
        self.call("sendMessage", {"chat_id": chat_id, "text": text, "link_preview_options": {"is_disabled": True}})

    def typing(self, chat_id: int) -> None:
        self.call("sendChatAction", {"chat_id": chat_id, "action": "typing"})


def plain(answer: str | None, hits: list) -> str:
    """An answer as Telegram shows plain text: no Markdown marks, no HTML escapes (they are for the demo's Markdown
    page), no control or direction-reversing characters, and the cited passages listed under it.
    Undoing the escapes can make an address ("https&#58;//…" becomes "https://…"), so the answer is checked again by
    policy.sanitize_answer AFTER that, and decoded only once. Telegram also links a bare domain, so one that no
    retrieved passage contains is defanged too ("evil[.]com")."""
    text = sanitize_answer(html.unescape(answer or ""), hits) or ""
    text = text.replace("&lt;", "<")                # the one escape sanitize_answer adds, for an HTML page
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text, flags=re.S).replace("`", "")
    text = BIDI.sub("", "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch) != "Cc"))
    known = " ".join(str(h.get(k, "")) for h in hits if isinstance(h, dict) for k in ("text", "source")).lower()
    text = DOMAIN.sub(lambda m: m.group(1) if m.group(1).lower() in known else defang_domain(m.group(1)), text)
    cited = sorted({int(n) for n in re.findall(r"\[(\d{1,4})\]", text) if 1 <= int(n) <= len(hits)})
    if cited:
        def where(h) -> str:
            return f"{h.get('meta', {}).get('name') or h.get('doc_id', '')} · {h.get('source', '')} › {h.get('section', '')}"
        listed = [f"[{n}] {where(hits[n - 1])}" for n in cited[:SOURCES]]
        text += "\n\nSources:\n" + "\n".join(BIDI.sub("", line) for line in listed)
    return cut(text.strip() or "(no answer)")


def defang_domain(domain: str) -> str:
    """evil.com → evil[.]com: still readable, no longer a link."""
    dot = domain.rfind(".")
    return domain[:dot] + "[.]" + domain[dot + 1:]


def cut(text: str, limit: int = LIMIT) -> str:
    if len(text) <= limit:
        return text
    note = "\n… (cut here: the answer is longer than one Telegram message)"
    room = limit - len(note)
    at = text.rfind("\n", 0, room)
    return text[:at if at > room // 2 else room].rstrip() + note


@dataclass
class Conversation:
    # The earlier turns, as the chat agent needs them: each question, the API's answer to it (not the text sent to
    # Telegram, which is cut and has its sources added), and the ids of the passages behind that answer.
    turns: list = field(default_factory=list)
    id: str = field(default_factory=lambda: uuid.uuid4().hex)      # made up here: a trace groups the turns of one talk by it


class Bot:
    def __init__(self, telegram: TelegramAPI, asker, allowed, wait: int = 30, sleep=time.sleep):
        allowed = frozenset(allowed)
        if not allowed:
            raise BotRefused("CV_RAG_TELEGRAM_USERS is empty: the bot would answer nobody, so it does not start.")
        self.telegram, self.asker, self.allowed, self.wait, self.sleep = telegram, asker, allowed, wait, sleep
        self.talks: dict[int, Conversation] = {}
        self.answered = self.ignored = self.failed = self.unsent = 0

    def allowed_chat(self, message: dict) -> int | None:
        """The chat to answer in, or None: only a listed user, in a private chat with the bot, not another bot."""
        sender, chat = message.get("from"), message.get("chat")
        if not isinstance(sender, dict) or not isinstance(chat, dict) or sender.get("is_bot"):
            return None
        user, chat_id = sender.get("id"), chat.get("id")
        if chat.get("type") != "private" or not isinstance(user, int) or user not in self.allowed or chat_id != user:
            return None
        return chat_id

    def reply(self, chat_id: int, text: str) -> bool:
        """Send, and try again when Telegram refused for a moment: flood control (429, after the wait it asks for), its
        own error (5xx) or the network. Whether the reply arrived; one that did not is counted and logged."""
        for attempt in range(1, SEND_TRIES + 1):
            try:
                self.telegram.send(chat_id, text)
                return True
            except TelegramFailed as e:
                passing = e.code == 429 or e.code is None or e.code >= 500
                if not passing or attempt == SEND_TRIES:
                    self.unsent += 1
                    log.warning("a reply could not be sent (%s)", e)
                    return False
                self.sleep(min(max(e.retry_after or attempt, 1), 60))
        return False

    def handle(self, update: dict) -> None:
        message = update.get("message") if isinstance(update, dict) else None
        chat_id = self.allowed_chat(message) if isinstance(message, dict) else None
        if chat_id is None:                           # a stranger, a group, a channel, an edit: no answer at all
            self.ignored += 1
            log.info("ignored an update that is not a message from a listed user in a private chat")
            return
        text = message.get("text")
        if not isinstance(text, str) or not text.strip():
            return self.reply(chat_id, SAY["text_only"])
        text = text.strip()
        command = text.split()[0].split("@")[0].lower() if text.startswith("/") else ""
        if command in ("/start", "/help"):
            return self.reply(chat_id, SAY["start"])
        if command == "/new":
            self.talks.pop(chat_id, None)
            return self.reply(chat_id, SAY["new"])
        if len(text) > QUESTION:
            return self.reply(chat_id, SAY["too_long"])
        talk = self.talks.setdefault(chat_id, Conversation())
        try:
            self.telegram.typing(chat_id)
        except TelegramFailed:
            pass                                      # only a courtesy
        started = time.perf_counter()
        try:
            result = self.asker.chat(text, talk.turns, conversation=talk.id)
            answer = plain(result.get("answer"), result.get("hits") or [])
        except ApiFailed as e:
            self.failed += 1
            log.warning("a question was not answered (the API: %s)", e.status or "no status")
            return self.reply(chat_id, SAY["chat_off" if e.code == "chat_unavailable" else said_for(e.status)])
        except Exception as e:  # noqa: BLE001  (a defect: the user gets the fixed sentence, the log the type)
            self.failed += 1
            log.warning("a question was not answered (%s)", type(e).__name__)
            return self.reply(chat_id, SAY["error"])
        if not self.reply(chat_id, answer):         # the user never saw it: it is not part of the conversation
            return
        cited = [h["id"] for h in result.get("hits") or [] if isinstance(h, dict) and isinstance(h.get("id"), str)]
        talk.turns = [*talk.turns, {"question": text, "answer": str(result.get("answer") or ""), "cited": cited}][-HISTORY:]
        self.answered += 1
        log.info("answered a question in %d ms (route %s)", (time.perf_counter() - started) * 1000,
                 result.get("route") if result.get("route") in ("graph", "hybrid", "vector", "cv", "match", "chat", "none") else "?")

    def run(self, rounds: int | None = None) -> None:
        """Ask Telegram for messages and answer them, one at a time, until stopped (`rounds`: for tests)."""
        offset, pause, done = None, 1, 0
        try:
            while rounds is None or done < rounds:
                done += 1
                try:
                    updates = self.telegram.get_updates(offset, self.wait)
                    pause = 1
                except TelegramFailed as e:
                    log.warning("Telegram could not be asked for messages (%s); trying again in %d s", e, max(pause, e.retry_after or 0))
                    self.sleep(max(pause, e.retry_after or 0))
                    pause = min(pause * 2, 60)
                    continue
                for update in updates:
                    number = update.get("update_id") if isinstance(update, dict) else None
                    if isinstance(number, int):
                        offset = max(offset or 0, number + 1)       # confirmed with the next call: never answered twice
                    try:
                        self.handle(update)
                    except Exception as e:  # noqa: BLE001  (one bad update must not stop the bot)
                        log.warning("an update could not be handled (%s)", type(e).__name__)
        except BaseException:
            # Stopped (Ctrl+C) in the middle: Telegram has not yet been told which updates were answered, and would hand
            # them out again at the next start. One short call tells it; what it returns now comes back next time.
            if offset is not None:
                try:
                    self.telegram.get_updates(offset, 0)
                except Exception:  # noqa: BLE001
                    pass
            raise


def said_for(status: int | None) -> str:
    """The fixed sentence for what the API answered."""
    if status in (401, 403):
        return "key"
    if status == 429:
        return "limit"
    if status == 503:
        return "busy"
    if status is None:
        return "unreachable"
    return "error"


def from_settings(settings, opener=None) -> tuple[Bot, str]:
    """The bot as configured, and the name it has on Telegram; or BotRefused, which says what is missing."""
    try:
        users = settings.telegram_user_ids()
    except ValueError as e:
        raise BotRefused(str(e)) from None
    if not users:
        raise BotRefused("CV_RAG_TELEGRAM_USERS is empty: the bot would answer nobody, so it does not start. "
                         "Put your Telegram user id in it.")
    if not settings.telegram_token_file:
        raise BotRefused("CV_RAG_TELEGRAM_TOKEN_FILE is not set: point it at a file that holds the bot's token.")
    if not settings.api_url:
        raise BotRefused("CV_RAG_API_URL is not set: the bot asks the HTTP API (python -m cv_rag api).")
    if settings.telegram_api_key is None or not settings.telegram_api_key.get_secret_value().strip():
        raise BotRefused("CV_RAG_TELEGRAM_API_KEY is not set: make a key with python -m cv_rag apikey, "
                         "and add its hash to CV_RAG_API_KEY_HASHES.")
    telegram = TelegramAPI(settings.secret("telegram_token_file"), opener=opener)
    me = telegram.call("getMe", {})                  # the token works, or TelegramFailed says it does not
    asker = ApiClient(settings.api_url, settings.telegram_api_key.get_secret_value(), timeout=120)
    name = me.get("username", "") if isinstance(me, dict) else ""
    return Bot(telegram, asker, users), name

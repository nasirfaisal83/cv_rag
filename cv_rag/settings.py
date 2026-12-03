"""Deployment settings: one typed, secret-safe view of the environment.

The retrieval flags live in pipeline.Config: they decide WHAT the pipeline does, and the ladder measures them.
These say WHERE and WITH WHAT it runs: the folders, the choice of LLM, the database, the HTTP API, tracing and the
cache (in memory or in Redis).
New deployment settings go here, so that there is one place to look.

Two choices keep secrets out of logs and error messages:
  - extra="ignore": an unknown key is skipped. The pydantic default raises an error that prints every value it
    was handed, and with a .env file that includes the API key.
  - every secret is a SecretStr: it prints as '**********' in repr(), in logs and in errors, and code that
    really needs it must ask for it by name with get_secret_value().

The values come from the environment, into which models.load_dotenv() has already read .env (the shell wins).
models.py still reads its own three variables directly; this module is what new code should use.
"""
from __future__ import annotations

import pathlib
import re
from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class SecretMissing(ValueError):
    """A password file that is set but cannot be read. The message names the setting and the file, never a content."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CV_RAG_", extra="ignore")

    llm: str = "hf"                                                        # CV_RAG_LLM: hf | openai | none
    hf_model: str = Field("Qwen/Qwen2.5-1.5B-Instruct", validation_alias="HF_MODEL")
    openai_base_url: str = Field("https://api.openai.com/v1", validation_alias="OPENAI_BASE_URL")
    openai_model: str = Field("gpt-4o-mini", validation_alias="OPENAI_MODEL")
    openai_api_key: SecretStr | None = Field(None, validation_alias="OPENAI_API_KEY")
    # Where the files are. Empty: the project folder's index/ and data/. The container uses /index and /data.
    index_dir: str = ""
    data_dir: str = ""
    database_url: str = ""          # CV_RAG_DATABASE_URL: empty = the SQLite file inside the index folder
    # A password is never written in .env or in a URL: it is read from a file that only you can read. `make secrets`
    # makes the files (secrets/), and the containers get them as compose secrets.
    database_password_file: str = ""        # the password of CV_RAG_DATABASE_URL's user

    # The HTTP API (cv_rag/api). It listens on this machine only unless the host is changed on purpose.
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    # SHA-256 of each key that may use the API, separated by commas. Made by `python -m cv_rag apikey`. A secret
    # type although a hash is not one: if a KEY is pasted here by mistake, no error message will print it.
    api_key_hashes: SecretStr = SecretStr("")
    api_rate_per_minute: int = 120          # requests per key
    api_llm_calls_per_day: int = 500        # LLM calls the whole API may make in one day
    # The demo as a client of the API (cv_rag/app.py): with a URL here it does not open the index itself.
    api_url: str = ""
    demo_api_key: SecretStr | None = None

    # One line per question in traces/<date>.jsonl (cv_rag/services/tracing.py), and/or every question as a timeline
    # in Langfuse (cv_rag/services/langfuse.py; make up-trace). Off unless asked for.
    trace: str = "off"                      # off | jsonl | langfuse | jsonl,langfuse
    trace_content: str = "ids"              # ids: no question, no answer, no CV text · full: the question and the answer too
    trace_dir: str = ""                     # empty = traces/ in the project folder
    # Langfuse. With trace_content=full (prompts, tool results, answers) only an address on this machine is accepted.
    langfuse_url: str = "http://127.0.0.1:3000"
    langfuse_public_key_file: str = ""      # secrets/langfuse/public_key (make secrets)
    langfuse_secret_key_file: str = ""      # secrets/langfuse/secret_key: a file, never the key
    # Answers given again without search or LLM call, in the API (cv_rag/services/cache.py). Off unless asked for.
    # Where candidate passages are searched (pipeline.Config.backend reads CV_RAG_SEARCH): local = Chroma and the
    # keyword index in memory · opensearch = an OpenSearch server (cv_rag/services/opensearch).
    search: str = "local"
    opensearch_url: str = ""                # https://127.0.0.1:9200; empty: OpenSearch is not used, not even by ingest
    opensearch_user: str = "cv_rag"
    opensearch_password_file: str = ""
    opensearch_ca_file: str = ""            # the certificate authority that signed the server's certificate (make secrets)
    cache: str = "off"                      # off | memory | redis
    redis_url: str = "redis://127.0.0.1:6379/0"     # no password in it: see redis_password_file
    redis_password_file: str = ""
    cache_ttl: int = 3600                   # seconds an answer may be given again
    cache_size: int = 256                   # answers kept; the one used longest ago goes first

    # The Telegram bot (cv_rag/services/telegram.py): a client of the API at CV_RAG_API_URL, off unless started.
    telegram_token_file: str = ""           # a file that holds the bot's token from @BotFather (never the token itself)
    telegram_users: str = ""                # the Telegram user ids it answers, separated by commas; empty: it does not start
    telegram_api_key: SecretStr | None = None   # the bot's own key for the API (python -m cv_rag apikey)

    def telegram_user_ids(self) -> frozenset[int]:
        """The user ids the bot answers. An entry that is not a number stops the start; the message names its position."""
        ids = set()
        for n, entry in enumerate((e.strip() for e in self.telegram_users.split(",")), 1):
            if not entry:
                continue
            if not re.fullmatch(r"[1-9]\d{0,15}", entry):
                raise ValueError(f"CV_RAG_TELEGRAM_USERS: entry {n} is not a Telegram user id (a number).")
            ids.add(int(entry))
        return frozenset(ids)

    def secret(self, name: str) -> str | None:
        """The content of a password file (`database_password_file`, `redis_password_file`), or None when none is set.
        A path that is not absolute is read from the project folder. The error names the setting, never the content."""
        where = getattr(self, name)
        if not where:
            return None
        path = pathlib.Path(where).expanduser()
        path = path if path.is_absolute() else ROOT / path
        try:
            value = path.read_text(encoding="utf-8").strip()
        except OSError as e:
            how = "Put the bot's token from @BotFather in it" if name == "telegram_token_file" else "Make it with: make secrets"
            raise SecretMissing(f"CV_RAG_{name.upper()}: the file {path} cannot be read ({type(e).__name__}). {how}.") from None
        if not value:
            raise SecretMissing(f"CV_RAG_{name.upper()}: the file {path} is empty.")
        return value

    def key_hashes(self) -> tuple[str, ...]:
        """The hashes of the keys that may use the API. An entry that is not a SHA-256 stops the start, and the
        message names its position only: the entry may be a key pasted by mistake."""
        entries = [e.strip().lower() for e in self.api_key_hashes.get_secret_value().split(",") if e.strip()]
        for n, entry in enumerate(entries, 1):
            if not re.fullmatch(r"[0-9a-f]{64}", entry):
                raise ValueError(f"CV_RAG_API_KEY_HASHES: entry {n} is not a SHA-256 hash (64 hex characters). "
                                 f"Make one with: python -m cv_rag apikey")
        return tuple(entries)


ROOT = pathlib.Path(__file__).resolve().parents[1]


@lru_cache
def get_settings() -> Settings:
    """The settings of this process, read once."""
    return Settings()

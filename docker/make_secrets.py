"""Make the passwords of the containers, once. `make secrets` runs this.

    secrets/redis_password      the Redis password (for cv_rag: CV_RAG_REDIS_PASSWORD_FILE)
    secrets/redis.conf          Redis's own settings, with that password: Redis reads it from this file, so the
                                password is on no command line and in no `docker inspect`
    secrets/postgres_password   the PostgreSQL password (POSTGRES_PASSWORD_FILE; for cv_rag: CV_RAG_DATABASE_PASSWORD_FILE)
    secrets/opensearch/         OpenSearch: our own certificate authority (root-ca.pem; its key is deleted once it has
                                signed), the node's and the admin's certificates, the two users' passwords
                                (cv_rag_password, admin_password) and their bcrypt hashes (internal_users.yml)
    secrets/langfuse/           Langfuse (profile trace): a password for each service it runs on (postgres_password,
                                redis_password + redis.conf, clickhouse_password, minio_password), its own three secrets
                                (salt, encryption_key, nextauth_secret), the key pair cv_rag sends traces with
                                (public_key, secret_key; for cv_rag: CV_RAG_LANGFUSE_*_KEY_FILE), the password of the
                                web login (ui_password) and langfuse.env: the same values as the environment lines the
                                two Langfuse containers read at their start, from a mounted file, so that none of them
                                is in compose.yml or in a `docker inspect`

The folder can be opened by you only (0700), and is git-ignored. The files in it are 0644, because compose mounts each
one into its container as it is, and the user inside (redis 999, postgres, the API's 10001) must be able to read it;
on this machine nobody but you can reach them through the folder.

A password that exists is never overwritten: a new one would lock the running containers out of their own data.
redis.conf is written again each time from the existing password, so that a newer version of these settings applies
(restart Redis to use it). Delete the folder (and `make down-all`) to start again.
"""
import os
import pathlib
import secrets
import subprocess
import sys
import tempfile
import uuid

ROOT = pathlib.Path(__file__).resolve().parents[1]
FOLDER = ROOT / "secrets"

REDIS_CONF = """# Made by docker/make_secrets.py. Answers in this Redis hold CV text: it needs a password, keeps nothing on disk,
# and is published on this machine only (compose.yml).
requirepass {password}
bind 0.0.0.0
protected-mode yes
save ""
appendonly no
maxmemory 96mb
maxmemory-policy allkeys-lru
rename-command FLUSHALL ""
rename-command FLUSHDB ""
rename-command CONFIG ""
rename-command DEBUG ""
rename-command MODULE ""
rename-command MIGRATE ""
rename-command REPLICAOF ""
rename-command SLAVEOF ""
rename-command SAVE ""
rename-command BGSAVE ""
rename-command BGREWRITEAOF ""
"""


def write(name: str, text: str, again: bool = False) -> bool:
    path = FOLDER / name
    if path.exists() and not again:
        os.chmod(path, 0o644)
        return False
    fresh = path.with_name(path.name + ".new")
    descriptor = os.open(fresh, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    with os.fdopen(descriptor, "w") as file:
        file.write(text)
    os.chmod(fresh, 0o644)
    os.replace(fresh, path)
    return True


SEARCH = FOLDER / "opensearch"
SUBJECT = "/O=cv_rag/OU=cv_rag/CN={}"


def openssl(*args: str) -> None:
    subprocess.run(["openssl", *args], check=True, capture_output=True)


def make_certificates() -> bool:
    """A certificate authority of our own, and the two certificates OpenSearch needs: the node's (valid for localhost,
    127.0.0.1 and `opensearch`, the name the API container uses) and the admin's. The authority's key signs them and is
    then deleted: nobody can sign another certificate in its name."""
    if (SEARCH / "node.pem").exists():
        return False
    with tempfile.TemporaryDirectory() as scratch:
        tmp = pathlib.Path(scratch)
        openssl("genrsa", "-out", str(tmp / "ca-key.pem"), "2048")
        openssl("req", "-new", "-x509", "-sha256", "-days", "730", "-key", str(tmp / "ca-key.pem"),
                "-subj", SUBJECT.format("cv_rag root CA"), "-out", str(SEARCH / "root-ca.pem"))
        for who, extensions in (("node", "subjectAltName=DNS:opensearch,DNS:localhost,IP:127.0.0.1\n"
                                         "keyUsage=digitalSignature,keyEncipherment\nextendedKeyUsage=serverAuth,clientAuth\n"),
                                ("admin", "keyUsage=digitalSignature,keyEncipherment\nextendedKeyUsage=clientAuth\n")):
            cn = "opensearch" if who == "node" else "admin"
            openssl("genrsa", "-out", str(tmp / f"{who}-raw.pem"), "2048")
            openssl("pkcs8", "-topk8", "-nocrypt", "-in", str(tmp / f"{who}-raw.pem"), "-out", str(SEARCH / f"{who}-key.pem"))
            openssl("req", "-new", "-key", str(SEARCH / f"{who}-key.pem"), "-subj", SUBJECT.format(cn), "-out", str(tmp / f"{who}.csr"))
            (tmp / f"{who}.ext").write_text(extensions)
            openssl("x509", "-req", "-sha256", "-days", "730", "-in", str(tmp / f"{who}.csr"), "-CA", str(SEARCH / "root-ca.pem"),
                    "-CAkey", str(tmp / "ca-key.pem"), "-CAcreateserial", "-CAserial", str(tmp / "ca.srl"),
                    "-extfile", str(tmp / f"{who}.ext"), "-out", str(SEARCH / f"{who}.pem"))
    for path in SEARCH.glob("*.pem"):
        os.chmod(path, 0o644)                       # the user inside the container (uid 1000) must read them
    return True


def make_search_users() -> list[str]:
    """The only two users of OpenSearch: admin (for setting up and troubleshooting) and cv_rag (its own indexes only)."""
    import bcrypt
    made = []
    for user in ("admin", "cv_rag"):
        if write(f"opensearch/{user}_password", secrets.token_urlsafe(32) + "\n"):
            made.append(f"opensearch/{user}_password")
    lines = ["# Made by docker/make_secrets.py. The only users of OpenSearch for cv_rag; no demo user.",
             "_meta:", '  type: "internalusers"', "  config_version: 2", ""]
    for user, role in (("admin", "all_access"), ("cv_rag", "cv_rag_role")):
        password = (SEARCH / f"{user}_password").read_text().strip().encode()
        old = (SEARCH / "internal_users.yml").read_text() if (SEARCH / "internal_users.yml").exists() else ""
        kept = next((line.split('"')[1] for i, line in enumerate(old.splitlines())
                     if line.strip().startswith("hash:") and old.splitlines()[i - 1].strip() == f"{user}:"), None)
        hashed = kept if kept and bcrypt.checkpw(password, kept.encode()) else bcrypt.hashpw(password, bcrypt.gensalt(12)).decode()
        lines += [f"{user}:", f'  hash: "{hashed}"', "  reserved: true" if user == "admin" else "  reserved: false",
                  f'  description: "{role}"', ""]
    text = "\n".join(lines)
    if not (SEARCH / "internal_users.yml").exists() or (SEARCH / "internal_users.yml").read_text() != text:
        write("opensearch/internal_users.yml", text, again=True)
        made.append("opensearch/internal_users.yml")
    return made


TRACE = FOLDER / "langfuse"
LOGIN = "hr@cv-rag.local"                           # the web login's name: a made-up address, it receives nothing
LANGFUSE_REDIS_CONF = """# Made by docker/make_secrets.py. Langfuse's own Redis holds its job queues: it has no port on this machine
# (compose.yml), needs a password, keeps nothing on disk, and never drops a job to make room (noeviction).
requirepass {password}
bind 0.0.0.0
protected-mode yes
save ""
appendonly no
maxmemory 96mb
maxmemory-policy noeviction
"""
LANGFUSE_ENV = """# Made by docker/make_secrets.py from the files beside it. Read by the two Langfuse containers at their start.
DATABASE_URL=postgresql://langfuse:{postgres_password}@langfuse-postgres:5432/langfuse
SALT={salt}
ENCRYPTION_KEY={encryption_key}
NEXTAUTH_SECRET={nextauth_secret}
CLICKHOUSE_PASSWORD={clickhouse_password}
REDIS_AUTH={redis_password}
LANGFUSE_S3_EVENT_UPLOAD_SECRET_ACCESS_KEY={minio_password}
LANGFUSE_S3_MEDIA_UPLOAD_SECRET_ACCESS_KEY={minio_password}
LANGFUSE_INIT_PROJECT_PUBLIC_KEY={public_key}
LANGFUSE_INIT_PROJECT_SECRET_KEY={secret_key}
LANGFUSE_INIT_USER_PASSWORD={ui_password}
"""
# name → how a new one is made. Hex only where the value becomes part of an address (DATABASE_URL) or must be hex.
LANGFUSE_VALUES = {
    "postgres_password": lambda: secrets.token_hex(24), "redis_password": lambda: secrets.token_hex(24),
    "clickhouse_password": lambda: secrets.token_hex(24), "minio_password": lambda: secrets.token_hex(24),
    "salt": lambda: secrets.token_hex(32), "encryption_key": lambda: secrets.token_hex(32),      # 256 bits, 64 hex characters
    "nextauth_secret": lambda: secrets.token_hex(32),
    "public_key": lambda: f"pk-lf-{uuid.uuid4()}", "secret_key": lambda: f"sk-lf-{uuid.uuid4()}",
    "ui_password": lambda: secrets.token_urlsafe(18),
}


def make_langfuse() -> list[str]:
    """Everything the Langfuse containers need. A value that exists is kept; redis.conf and langfuse.env are written
    again from the values, so a newer form of them applies (restart the containers to use it)."""
    TRACE.mkdir(mode=0o755, exist_ok=True)          # inside the 0700 folder, as opensearch/
    made, values = [], {}
    for name, fresh in LANGFUSE_VALUES.items():
        if write(f"langfuse/{name}", fresh() + "\n"):
            made.append(f"langfuse/{name}")
        values[name] = (TRACE / name).read_text().strip()
    for name, text in (("redis.conf", LANGFUSE_REDIS_CONF.format(password=values["redis_password"])),
                       ("langfuse.env", LANGFUSE_ENV.format(**values))):
        if (TRACE / name).exists() and (TRACE / name).read_text() == text:
            os.chmod(TRACE / name, 0o644)
        elif write(f"langfuse/{name}", text, again=True):
            made.append(f"langfuse/{name}")
    return made


def main() -> int:
    FOLDER.mkdir(mode=0o700, exist_ok=True)
    os.chmod(FOLDER, 0o700)
    made = []
    if write("redis_password", secrets.token_urlsafe(32) + "\n"):
        made.append("redis_password")
    password = (FOLDER / "redis_password").read_text().strip()
    if (FOLDER / "redis.conf").exists() and (FOLDER / "redis.conf").read_text() == REDIS_CONF.format(password=password):
        os.chmod(FOLDER / "redis.conf", 0o644)
    elif write("redis.conf", REDIS_CONF.format(password=password), again=True):
        made.append("redis.conf")
    if write("postgres_password", secrets.token_urlsafe(32) + "\n"):
        made.append("postgres_password")
    SEARCH.mkdir(mode=0o755, exist_ok=True)         # inside the 0700 folder: nobody else on this machine gets this far
    if make_certificates():
        made.append("opensearch certificates")
    made += make_search_users()
    made += make_langfuse()
    print(f"secrets/: {', '.join(made) + ' made' if made else 'every file was already there; nothing changed'}.")
    print("""To use the containers from this machine (not from the API container: compose sets that one), add to .env:

  CV_RAG_CACHE=redis
  CV_RAG_REDIS_URL=redis://127.0.0.1:6379/0
  CV_RAG_REDIS_PASSWORD_FILE=secrets/redis_password
  CV_RAG_DATABASE_URL=postgresql+psycopg://cv_rag@127.0.0.1:5433/cv_rag
  CV_RAG_DATABASE_PASSWORD_FILE=secrets/postgres_password
  CV_RAG_OPENSEARCH_URL=https://127.0.0.1:9200
  CV_RAG_OPENSEARCH_PASSWORD_FILE=secrets/opensearch/cv_rag_password
  CV_RAG_OPENSEARCH_CA_FILE=secrets/opensearch/root-ca.pem
  CV_RAG_SEARCH=opensearch             # to search with it (ingest fills it as soon as the URL is set)
  CV_RAG_TRACE=langfuse                # traces to Langfuse (make up-trace); jsonl,langfuse for both
  CV_RAG_LANGFUSE_PUBLIC_KEY_FILE=secrets/langfuse/public_key
  CV_RAG_LANGFUSE_SECRET_KEY_FILE=secrets/langfuse/secret_key""")
    print(f"\nLangfuse's page (make up-trace): http://127.0.0.1:3000, login {LOGIN}, password in secrets/langfuse/ui_password.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

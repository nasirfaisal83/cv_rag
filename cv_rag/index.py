"""Two indexes over the same chunks, because each finds what the other misses.

  VectorStore  Chroma (persistent, cosine). Finds MEANING: "suggest products to shoppers" ≈ "recommendation
               engine". Blurs exact tokens: CAND-004 vs CAND-014 look alike to an embedding.
  BM25         Classic keyword ranking, written out in 40 lines. Finds EXACT words: names, IDs, tool
               names, certificates. Knows nothing about synonyms.

Both index the chunk's `context` text (name + section prefix + text) and carry the chunk's metadata,
so filters apply before ranking in both.
"""
from __future__ import annotations

import atexit
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import sys
import weakref
import zipfile
from collections import Counter

import numpy as np

STOP = set("a about an and are as at be but by can do does for from has have how i if in is it its me my of on or "
           "our should so that the their them then there these they this to us was we what when where which who why "
           "will with would you your".split())


ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def tokenize(text: str) -> list[str]:
    """Lowercase words; keeps 'cand-004' and 'power-bi' as single tokens.
    Only A-Z are lowered: str.lower() would also turn two non-ASCII letters into ASCII ones (the Kelvin sign into "k",
    "İ" into "i" and a dot), and OpenSearch's analyzer, which must cut words exactly as this does, cannot."""
    return [t for t in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.translate(ASCII_LOWER)) if t not in STOP]


def as_hit(chunk: dict, score: float, rank: int, via: str) -> dict:
    return {"rank": rank, "id": chunk["id"], "doc_id": chunk["doc_id"], "source": chunk["source"],
            "section": chunk["section"], "text": chunk["text"], "context": chunk.get("context", chunk["text"]),
            "score": float(score), "via": via, "meta": chunk["meta"]}


class IndexInUse(RuntimeError):
    """Another program has this index open, or this one still does: it cannot be opened or rebuilt right now."""


_LOCKS: dict[str, object] = {}      # index folder → its open lock file, kept until this process ends
_OPEN: Counter = Counter()          # chunking folder → how many VectorStores of this process have it open


def lock_index(root: str | pathlib.Path) -> None:
    """Take an index folder for this process, or raise IndexInUse at once. One program per index folder.

    Why: Chroma is safe for several threads, not for several processes on one folder, and it rewrites its index
    files even when it only reads. Measured here: a program that reads while another one rebuilds the index
    crashes ("collection does not exist"). Two readers were fine in 20 measured rounds, but once, on a loaded
    machine, a second program on the index coincided with wrong rows in the ladder. Wrong answers that look right
    are the worst failure this project can have, so a second program is refused rather than risked.

    The lock is per process: every Pipeline of this process shares it. The operating system releases it when the
    process ends, however it ends, so a crash cannot leave the index locked. No flock (Windows): not enforced."""
    root = pathlib.Path(root).resolve()
    if str(root) in _LOCKS:
        return
    try:
        import fcntl
    except ImportError:
        return
    if not root.is_dir():                       # never create the folder: a version that was just deleted must stay deleted
        raise FileNotFoundError(NO_INDEX)
    handle = open(root / ".lock", "a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.seek(0)
        owner = handle.read().strip() or "another program"
        handle.close()
        raise IndexInUse(f"The index in {root} is in use by {owner}. Only one program can open it at a time. "
                         f"Stop that program first, or ask it instead of opening the index again.") from None
    script = pathlib.Path(sys.argv[0] or "python")          # never the full command line: it can hold a question
    program = script.parent.name if script.name == "__main__.py" else script.name
    handle.seek(0)
    handle.truncate()
    handle.write(f"process {os.getpid()} ({' '.join([program, *sys.argv[1:2]])})")
    handle.flush()
    _LOCKS[str(root)] = handle


def _release(client, key: str) -> None:
    _OPEN[key] -= 1
    try:
        client.close()                  # the last client of a folder closes Chroma's files for it
    except Exception:  # noqa: BLE001  (nothing useful can be done about it while an object is being collected)
        pass
    unlock_index(pathlib.Path(key).parent)


def unlock_index(root) -> bool:
    """Give a folder's lock back when nothing of this program reads it any more, so that a version this program has
    moved on from can be deleted. False when a store of this program still has it open."""
    root = str(pathlib.Path(root).resolve())
    if any(count > 0 and str(pathlib.Path(folder).parent) == root for folder, count in _OPEN.items()):
        return False
    handle = _LOCKS.pop(root, None)
    if handle:
        handle.close()
    return True


class VectorStore:
    def __init__(self, folder: str | pathlib.Path, embedder, name: str = "cvs"):
        import chromadb
        lock_index(pathlib.Path(folder).parent)             # the index folder is the parent of the chunking folders
        self.client = chromadb.PersistentClient(path=str(folder))
        key = str(pathlib.Path(folder).resolve())
        _OPEN[key] += 1
        self.close = weakref.finalize(self, _release, self.client, key)     # also runs when this object is collected
        self.embedder, self.name = embedder, name
        self.collection = None

    def rebuild(self, chunks: list[dict], reuse: dict | None = None) -> int:
        """Delete and recreate: indexing is idempotent, so `index` can be run any time.
        `reuse`: vectors that were computed before, by the hash of the text they were computed from (text_hash). A chunk
        whose text to embed has not changed gets its old vector; only the others go through the model. The metadata is
        always written fresh. Afterwards `self.vectors` holds every vector in the order of `chunks`, and `self.embedded`
        says how many of them were computed now."""
        try:
            self.client.delete_collection(self.name)
        except Exception:  # noqa: BLE001  (did not exist yet)
            pass
        self.collection = self.client.create_collection(self.name, metadata={"hnsw:space": "cosine"})
        reuse = reuse or {}
        hashes = [text_hash(c["context"]) for c in chunks]
        new = [i for i, h in enumerate(hashes) if h not in reuse]
        fresh = self.embedder.encode([chunks[i]["context"] for i in new]) if new else np.zeros((0, 0), dtype=np.float32)
        computed = dict(zip(new, fresh))
        self.vectors = np.asarray([computed[i] if i in computed else reuse[hashes[i]] for i in range(len(chunks))], dtype=np.float32)
        self.embedded = len(new)
        for i in range(0, len(chunks), 256):
            batch = chunks[i:i + 256]
            self.collection.add(ids=[c["id"] for c in batch], documents=[c["text"] for c in batch],
                                metadatas=[c["meta"] for c in batch], embeddings=self.vectors[i:i + 256].tolist())
        return self.collection.count()

    def open(self, chunks: list[dict] | None = None) -> "VectorStore":
        """Open the stored collection. With `chunks`, hits carry the full chunk (incl. its context text)."""
        self.collection = self.client.get_collection(self.name)
        self.by_id = {c["id"]: c for c in chunks or []}
        return self

    def find(self, query: str, k: int, filters=None) -> list[dict]:
        """search() with a Filters object, rendered for Chroma."""
        return self.search(query, k, where=filters.to_where() if filters else None)

    def search(self, query: str, k: int, where: dict | None = None, via: str = "vector") -> list[dict]:
        n = min(k, self.collection.count())
        if n == 0:
            return []
        res = self.collection.query(query_embeddings=self.embedder.encode([query]).tolist(), n_results=n, where=where)
        hits = []
        for r, (cid, doc, meta, dist) in enumerate(zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]), 1):
            chunk = self.by_id.get(cid) or {"id": cid, "doc_id": meta["doc_id"], "source": meta["source"],
                                            "section": meta.get("section", ""), "text": doc, "meta": meta}
            hits.append(as_hit(chunk, 1 - dist, r, via))     # cosine similarity = 1 - cosine distance
        return hits


class BM25:
    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.docs = [tokenize(c["context"]) for c in chunks]
        self.lengths = np.array([len(d) for d in self.docs], dtype=float)
        # The statistics as Lucene (OpenSearch) keeps them: a passage with no word at all (a CV in a script with no
        # ASCII letters) counts neither in the number of passages nor in the average length.
        counted = [len(d) for d in self.docs if d]
        self.avg = float(np.mean(counted)) if counted else 1.0
        self.tf = [Counter(d) for d in self.docs]
        df = Counter(t for d in self.docs for t in set(d))
        n = len(counted)
        self.idf = {t: math.log((n - f + 0.5) / (f + 0.5) + 1) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(len(self.docs))
        for t in tokenize(query):
            if t not in self.idf:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(t, 0)
                if f:
                    norm = f + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg)
                    s[i] += self.idf[t] * f * (self.k1 + 1) / norm
        return s

    def find(self, query: str, k: int, filters=None) -> list[dict]:
        """search() with a Filters object, as a predicate."""
        return self.search(query, k, allow=filters.allows if filters else None)

    def search(self, query: str, k: int, allow=None) -> list[dict]:
        s = self.scores(query)
        order = [i for i in np.argsort(-s, kind="stable") if s[i] > 0 and (allow is None or allow(self.chunks[i]["meta"]))]
        return [as_hit(self.chunks[i], s[i], r, "keyword") for r, i in enumerate(order[:k], 1)]


def save_chunks(chunks: list[dict], folder: str | pathlib.Path) -> None:
    pathlib.Path(folder).mkdir(parents=True, exist_ok=True)
    (pathlib.Path(folder) / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False))


def load_chunks(folder: str | pathlib.Path) -> list[dict]:
    path = pathlib.Path(folder) / "chunks.json"
    if not path.exists():
        raise FileNotFoundError(NO_INDEX)
    return json.loads(path.read_text())


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def save_vectors(folder, chunks: list[dict], vectors: np.ndarray, model: str) -> None:
    """The vectors of a version as a plain file beside its Chroma store: the hash of each embedded text, its vector,
    and the model that made them. The next build reads THIS file, never the store, which another program may have open.
    It holds numbers only: no text."""
    np.savez(pathlib.Path(folder) / "vectors.npz", hashes=np.array([text_hash(c["context"]) for c in chunks]),
             vectors=np.asarray(vectors, dtype=np.float32), model=np.array(model))


def load_vectors(folder, model: str) -> dict:
    """{text hash: vector} of an earlier version, or {} when there is none or another model made them."""
    path = pathlib.Path(folder) / "vectors.npz"
    if not path.is_file():
        return {}
    try:
        with np.load(path, allow_pickle=False) as saved:
            hashes, vectors = saved["hashes"], saved["vectors"]
            if str(saved["model"]) != model or len(hashes) != len(vectors):
                return {}
            return dict(zip((str(h) for h in hashes), vectors))
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):     # cut short, or not what it should be: embed again
        return {}


# ---------------------------------------------------------------- versions: an index is never changed, it is replaced
# index/
#   CURRENT            the number of the version in use, replaced in ONE step
#   versions/3/        sections/ naive/ (Chroma + chunks.json + vectors.npz) · cv_rag.db · version.json · COMPLETE
#   .build.lock        held by whoever is building the next version
#
# A version is built in a folder of its own, marked COMPLETE as the very last thing, and only then named in CURRENT.
# So a reader sees the old index or the new one, never half of each, and a build that is interrupted leaves a folder
# that nobody will ever read. Because each version has its own folder, it also has its own lock: a new version can be
# built while a running program still answers from the old one.
VERSIONS, CURRENT, COMPLETE, IDENTITY = "versions", "CURRENT", "COMPLETE", "ID"
NO_INDEX = "No index yet: run  python -m cv_rag index"


def version_dir(index_dir, number: int) -> pathlib.Path:
    return pathlib.Path(index_dir) / VERSIONS / str(number)


def current_version(index_dir) -> int | None:
    """The number in CURRENT, or None when there is no index. It does not say that the version is usable."""
    try:
        text = (pathlib.Path(index_dir) / CURRENT).read_text().strip()
    except OSError:
        return None
    return int(text) if text.isdigit() else None


def current_dir(index_dir) -> pathlib.Path:
    """The folder of the version in use. Only a COMPLETE version is ever handed out."""
    number = current_version(index_dir)
    folder = version_dir(index_dir, number) if number is not None else None
    if folder is None or not (folder / COMPLETE).is_file():
        raise FileNotFoundError(NO_INDEX)
    return folder


def home_of(folder) -> pathlib.Path:
    """Where the files of an index are: the current version when `folder` is an index folder, else `folder` itself
    (a version that is being built, which CURRENT does not name yet)."""
    folder = pathlib.Path(folder)
    return current_dir(folder) if (folder / CURRENT).exists() else folder


def index_id(index_dir, create: bool = False) -> str:
    """The identity of an index folder in an outside database (PostgreSQL), which can hold the rows of several indexes:
    the one on this machine and the one in the container. Each reads and deletes only its own rows.

    The file holds a random id AND the folder it was made for. A copy of the folder (`cp -r index index-2`) carries the
    file but is somewhere else, so it is not that index: reading gives "" (no rows, "run ingest"), and its first build
    (`create`) gives it an id of its own. Without that, a copy and its original would delete each other's rows."""
    folder = pathlib.Path(index_dir).resolve()
    path = folder / IDENTITY
    try:
        words = path.read_text().split()
    except OSError:
        words = []
    if len(words) >= 2 and pathlib.Path(" ".join(words[1:])) == folder:
        return words[0]
    if len(words) == 1 and create:                  # made before the folder was written into the file: claim it here
        path.write_text(f"{words[0]} {folder}\n")
        return words[0]
    if not create:
        return ""
    import uuid
    folder.mkdir(parents=True, exist_ok=True)
    fresh = uuid.uuid4().hex
    path.write_text(f"{fresh} {folder}\n")
    return fresh


def scope_of(home) -> tuple[pathlib.Path, str, int]:
    """(index folder, its id, the version number) of a version folder (index/versions/3). A folder that is not a
    version (an index from before versions, a test's own folder) is its own index, version 0."""
    home = pathlib.Path(home).resolve()
    if home.parent.name == VERSIONS and home.name.isdigit():
        root = home.parent.parent
        return root, index_id(root), int(home.name)
    return home, index_id(home), 0


def all_versions(index_dir) -> list[int]:
    root = pathlib.Path(index_dir) / VERSIONS
    return sorted(int(p.name) for p in root.iterdir() if p.is_dir() and p.name.isdigit()) if root.is_dir() else []


def publish(index_dir, number: int) -> None:
    """Make a finished version the one in use: mark it complete, then replace CURRENT in one step."""
    index_dir = pathlib.Path(index_dir)
    (version_dir(index_dir, number) / COMPLETE).write_text("complete\n")
    fresh = index_dir / f"{CURRENT}.new"
    fresh.write_text(f"{number}\n")
    os.replace(fresh, index_dir / CURRENT)          # atomic: a reader gets the old number or the new one


def _grab(folder):
    """This folder's lock, for a moment, when nobody has it: an open file to close afterwards, else None."""
    folder = pathlib.Path(folder)
    if str(folder.resolve()) in _LOCKS:
        return None
    try:
        import fcntl
        handle = open(folder / ".lock", "a+")
    except (ImportError, OSError):
        return None
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


def held(folder) -> bool:
    """Whether some program (this one included) has this folder locked."""
    handle = _grab(folder)
    if handle:
        handle.close()
    return handle is None and (pathlib.Path(folder) / ".lock").exists()


def take_current(index_dir, tries: int = 5) -> pathlib.Path:
    """The folder of the version in use, LOCKED for this program. The lock comes first and the check after it: between
    reading CURRENT and taking the lock a new version can be published and the old one deleted, and a reader must
    never open a folder that is on its way out. When that happens it simply looks again."""
    for _ in range(tries):
        home = current_dir(index_dir)
        try:
            lock_index(home)
        except FileNotFoundError:                   # deleted between the two lines above
            continue
        except IndexInUse:
            if current_version(index_dir) != int(home.name):
                continue                            # it was whoever deletes it that had the lock
            raise
        if current_version(index_dir) == int(home.name) and (home / COMPLETE).is_file():
            return home
        unlock_index(home)
    raise FileNotFoundError(NO_INDEX)


def stale(index_dir) -> bool:
    """Whether something is on the disk that nobody should read any more: an older version, or the old flat layout."""
    index_dir = pathlib.Path(index_dir)
    return len(all_versions(index_dir)) > 1 or (index_dir / "sections").exists() or (index_dir / "cv_rag.db").exists()


def prune(index_dir) -> list[int]:
    """Delete every version OLDER than the current one that no program holds, and what the old flat layout left behind.
    Not housekeeping: a version that is kept still holds the text of every CV that was removed since. A version that
    a running program still answers from stays until that program has moved on; whoever looks next deletes it.
    Only older ones: a higher number is a version that is being built, or was just published, and is not garbage.
    The lock is held while a folder is deleted, so a reader cannot open it halfway."""
    index_dir, keep, gone = pathlib.Path(index_dir), current_version(index_dir), []
    if keep is None or not (version_dir(index_dir, keep) / COMPLETE).is_file():
        return gone                                 # no usable current version: delete nothing
    for number in all_versions(index_dir):
        if number >= keep:
            continue
        folder = version_dir(index_dir, number)
        handle = _grab(folder) if (folder / ".lock").exists() else None
        if handle is None and (folder / ".lock").exists():
            continue                                # somebody reads it
        shutil.rmtree(folder, ignore_errors=True)
        gone.append(number)
        if handle:
            handle.close()
    legacy = [index_dir / name for name in ("sections", "naive", "cv_rag.db")]
    if any(path.exists() for path in legacy):       # before versions: index/sections, index/naive, index/cv_rag.db, index/.lock
        handle = _grab(index_dir) if (index_dir / ".lock").exists() else None
        if handle is not None or not (index_dir / ".lock").exists():
            for path in legacy:
                shutil.rmtree(path, ignore_errors=True) if path.is_dir() else path.unlink(missing_ok=True)
            (index_dir / ".lock").unlink(missing_ok=True)
        if handle:
            handle.close()
    if gone:                                        # the rows of the deleted versions in an outside database (PostgreSQL)
        forget_rows(index_dir)
    return gone


def forget_rows(index_dir) -> None:
    """Delete what other services keep of every version whose folder is gone: the rows in the outside database, the
    indexes in OpenSearch, the traces with content in Langfuse. Never an error for whoever triggered it: the next
    build tries again (ingest calls this at its end, whatever happened)."""
    import logging
    try:
        from .services.database import drop_old_rows
        drop_old_rows(index_dir)
    except Exception as e:  # noqa: BLE001
        logging.getLogger("cv_rag.index").warning("old rows in the outside database could not be deleted (%s)", type(e).__name__)
    try:
        from .services.opensearch.client import drop_versions
        drop_versions(index_id(index_dir), lambda: all_versions(index_dir), current_version(index_dir))
    except Exception as e:  # noqa: BLE001
        logging.getLogger("cv_rag.index").warning("old OpenSearch indexes could not be deleted (%s)", type(e).__name__)
    try:                                            # a trace with content quotes the CVs of the version it was answered from
        from .services.langfuse import forget_versions
        forget_versions(index_dir)
    except Exception as e:  # noqa: BLE001
        logging.getLogger("cv_rag.index").warning("old traces in Langfuse could not be deleted (%s)", type(e).__name__)


def hold(home, what: str) -> str:
    """Count `what` (an OpenSearch reader) as a reader of the version folder `home`, as a Chroma store is counted: the
    folder's lock is given back only when the last of them lets go. Returns the key for let_go()."""
    key = str((pathlib.Path(home) / what).resolve())
    _OPEN[key] += 1
    return key


def let_go(key: str) -> None:
    _OPEN[key] -= 1
    unlock_index(pathlib.Path(key).parent)


_LEAVING: set[str] = set()


def prune_on_exit(index_dir) -> None:
    """When this program ends, let go of what it read and delete what nobody reads any more. Without this, the version
    a one-shot command or the demo was reading when a new one was published would stay until the next `ingest`."""
    key = str(pathlib.Path(index_dir).resolve())
    if key in _LEAVING:
        return
    _LEAVING.add(key)

    def leave():
        for root in [r for r in _LOCKS if r.startswith(key)]:
            _LOCKS.pop(root).close()                # the program is ending: nothing of it will read again
        try:
            prune(key)
        except Exception:  # noqa: BLE001  (never an error on the way out)
            pass
    atexit.register(leave)


class building:
    """`with building(index_dir):` one builder at a time. Two that started together would pick the same number."""

    def __init__(self, index_dir):
        self.index_dir, self.handle = pathlib.Path(index_dir), None

    def __enter__(self):
        self.index_dir.mkdir(parents=True, exist_ok=True)
        try:
            import fcntl
        except ImportError:
            return self
        self.handle = open(self.index_dir / ".build.lock", "a+")
        try:
            fcntl.flock(self.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.handle.close()
            raise IndexInUse(f"Another program is building the index in {self.index_dir} right now. Wait for it to finish.") from None
        return self

    def __exit__(self, *exc):
        if self.handle:
            self.handle.close()                     # closing the file gives the lock back
        return False

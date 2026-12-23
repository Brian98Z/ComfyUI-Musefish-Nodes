"""Read-only metadata from supported upstream model repositories.

No model weights are downloaded here. ``blob`` is the Git blob SHA-1 (for
HF LFS files, this identifies the pointer, not the downloaded weights).
``sha256`` identifies the downloadable contents; Demucs publishes only a
SHA-256 prefix, as used by torch.hub's check_hash option.
"""

import re
from urllib.parse import quote, urlencode

import requests


_HF = "https://huggingface.co"
_MS = "https://www.modelscope.cn"
_DEMUCS_NAME = "955717e8-8726e21a.th"
_DEMUCS_URL = "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/" + _DEMUCS_NAME
_TIMEOUT = (10, 45)
_REPO_PART = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")


def _repo_id(repo: str, *, modelscope: bool = False) -> str:
    parts = repo.split("/")
    if (len(parts) not in (1, 2)
            or not all(_REPO_PART.fullmatch(part) for part in parts)
            or (modelscope and (len(parts) != 2 or parts[0] != "iic"))):
        raise ValueError(f"Invalid model repository: {repo!r}")
    return repo


def _path(value: str) -> str:
    if (not isinstance(value, str) or "\\" in value
            or any(part in ("", ".", "..") for part in value.split("/"))
            or any(ord(char) < 32 or ord(char) == 127 for char in value)):
        raise ValueError(f"Invalid remote filename: {value!r}")
    return value


def _size(value: int) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"Invalid or missing file size: {value!r}")
    return value


def _hash(value: str | None, length: int, *, required: bool = False) -> str:
    if value in (None, "") and not required:
        return ""
    if not isinstance(value, str) or not re.fullmatch(rf"[0-9a-fA-F]{{{length}}}", value):
        raise ValueError(f"Invalid or missing {length}-digit hash: {value!r}")
    return value.lower()


def _check_response(response: requests.Response) -> None:
    response.raise_for_status()
    # Never follow metadata redirects to a host supplied by the remote server.
    if response.status_code != 200:
        raise ValueError(f"Unexpected upstream HTTP status {response.status_code}")


def _json(session: requests.Session, url: str, **params) -> dict:
    with session.get(url, params=params, timeout=_TIMEOUT, allow_redirects=False) as response:
        _check_response(response)
        data = response.json()
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object from upstream")
    return data


def _entries(rows: list):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Missing or empty upstream file listing")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid upstream file entry")
        yield row


def _add(files: dict, name: str, *, url: str, version: str, size: int,
         sha256: str = "", blob: str = "") -> None:
    if name in files:
        raise ValueError(f"Duplicate upstream file: {name!r}")
    files[name] = {"url": url, "version": version, "size": size,
                   "sha256": sha256, "blob": blob}


def _hf(session: requests.Session, repo: str) -> dict:
    # The API returns the commit and its siblings together. Pin every resolve
    # URL to that commit so a later branch update cannot change the payload.
    data = _json(session, f"{_HF}/api/models/{repo}", blobs="true")
    revision = _hash(data.get("sha"), 40, required=True)
    files = {}
    for row in _entries(data.get("siblings")):
        name = _path(row.get("rfilename"))
        lfs = row.get("lfs") or {}
        if not isinstance(lfs, dict):
            raise ValueError(f"Invalid LFS metadata for {name!r}")
        _add(files, name, url=f"{_HF}/{repo}/resolve/{revision}/{quote(name, safe='/')}",
             version=revision, size=_size(lfs.get("size", row.get("size"))),
             sha256=_hash(lfs.get("sha256"), 64), blob=_hash(row.get("blobId"), 40))
    return files


def _ms(session: requests.Session, repo: str) -> dict:
    base = f"{_MS}/api/v1/models/{repo}/repo"
    data = _json(session, base + "/files", Revision="master", Recursive="true")
    if data.get("Success") is not True or data.get("Code") != 200:
        raise ValueError(f"ModelScope API error: {data.get('Message', data.get('Code'))}")
    payload = data.get("Data")
    if not isinstance(payload, dict):
        raise ValueError("Missing ModelScope file listing")
    files = {}
    for row in _entries(payload.get("Files")):
        kind = row.get("Type")
        if kind == "tree":
            continue
        if kind != "blob":
            raise ValueError(f"Unexpected ModelScope file type: {kind!r}")
        name = _path(row.get("Path"))
        # ModelScope reports the last modifying commit per file, not the Git
        # blob object ID. Its download endpoint accepts this commit directly.
        revision = _hash(row.get("Revision"), 40)
        query = urlencode({"Revision": revision or "master", "FilePath": name})
        _add(files, name, url=f"{base}?{query}", version=revision,
             size=_size(row.get("Size")), sha256=_hash(row.get("Sha256"), 64))
    if not files:
        raise ValueError("Empty ModelScope file listing")
    return files


def _demucs(session: requests.Session) -> dict:
    with session.head(_DEMUCS_URL, timeout=_TIMEOUT, allow_redirects=False,
                      headers={"Accept-Encoding": "identity"}) as response:
        _check_response(response)
        size = _size(int(response.headers.get("Content-Length", "-1")))
    return {_DEMUCS_NAME: {"url": _DEMUCS_URL, "version": "8726e21a", "size": size,
                           "sha256": "8726e21a", "blob": ""}}


def fetch(source: str, proxy: str) -> dict:
    """Return remote POSIX paths mapped to URL, version, size and hashes.

    Supported sources: ``hf:<repo>``, ``ms:iic/<name>``, ``demucs``.
    An empty proxy means direct access. Network, HTTP and metadata failures
    raise an exception; a failure never masquerades as an empty file list.
    """
    if source.startswith("hf:"):
        repo = _repo_id(source[3:])
        loader = _hf
    elif source.startswith("ms:"):
        repo = _repo_id(source[3:], modelscope=True)
        loader = _ms
    elif source == "demucs":
        repo = None
        loader = _demucs
    else:
        raise ValueError(f"Unsupported model source: {source!r}")

    with requests.Session() as session:
        session.trust_env = False
        if proxy:
            session.proxies.update({"http": proxy, "https": proxy})
        if repo is None:
            return loader(session)
        return loader(session, repo)

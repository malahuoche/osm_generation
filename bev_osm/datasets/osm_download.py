"""Bounded, serial public OSM downloads with verified cache and provenance.

Boxes are (west, south, east, north), in degrees. Coverage describes requested
areas, not the bounding box of returned objects (complete ways can extend out).
Public Overpass is for small extracts, not bulk/planet downloading:
https://dev.overpass-api.de/overpass-doc/en/preface/commons.html
https://wiki.openstreetmap.org/wiki/Overpass_API/Overpass_QL
"""

import datetime as dt
import email.utils
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import socket
import ssl
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

DEFAULT_ENDPOINT = "https://overpass-api.de/api/interpreter"
OSM_API_ENDPOINT = "https://api.openstreetmap.org/api/0.6"
TILE_DEGREES = 0.005
MAX_TILES = 256
MAX_RESPONSE_BYTES = 64 * 1024 * 1024
MAX_API_FOLLOWUPS = 32
ATTRIBUTION = "© OpenStreetMap contributors"
LICENSE_URL = "https://www.openstreetmap.org/copyright"
HEADERS = {"User-Agent": "bev-osm-research-preprocessing/1.1", "Accept": "application/xml"}


def _bbox(box):
    if len(box) != 4:
        raise ValueError("bbox must be [west, south, east, north]")
    w, s, e, n = [float(v) for v in box]
    if not all(math.isfinite(v) for v in (w, s, e, n)):
        raise ValueError("bbox contains non-finite values")
    if not (-180 <= w < e <= 180 and -90 <= s < n <= 90):
        raise ValueError("Invalid bbox; split antimeridian-spanning regions explicitly")
    return [w, s, e, n]


def _digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _fingerprint(element):
    # Attribute/tag ordering is not meaningful. Way-node and relation-member
    # ordering is meaningful, so retain it when checking overlapping extracts.
    tags = sorted(tuple(sorted(t.attrib.items())) for t in element.findall("tag"))
    refs = [(c.tag, tuple(sorted(c.attrib.items()))) for c in element if c.tag != "tag"]
    return (tuple(sorted(element.attrib.items())), tuple(tags), tuple(refs))


def _objects(root):
    objects = {}
    for element in root:
        if element.tag not in ("node", "way", "relation"):
            continue
        ident = element.get("id")
        if ident is None or not ident.lstrip("-").isdigit():
            raise ValueError(f"Invalid OSM {element.tag} id")
        key = (element.tag, ident)
        if key in objects and _fingerprint(objects[key]) != _fingerprint(element):
            raise ValueError(f"Conflicting OSM object {key}; versions/content differ")
        objects[key] = element
    return objects


def _validate_root(root, *, complete=True):
    if root.tag != "osm" or root.find("remark") is not None or root.find("error") is not None:
        raise ValueError("OSM server returned invalid/incomplete XML (error or remark)")
    objects = _objects(root)
    if complete and not any(kind == "node" for kind, _ in objects):
        raise ValueError("OSM source has no nodes; cannot use an empty extract as map supervision")
    for (kind, ident), element in objects.items():
        if element.get("visible") == "false":
            raise ValueError(f"Deleted OSM object {kind}/{ident} in current extract")
        if kind == "node":
            try:
                lat, lon = float(element.get("lat")), float(element.get("lon"))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"OSM node {ident} has no valid coordinates") from exc
            if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
                raise ValueError(f"OSM node {ident} coordinates out of range")
        refs = [("node", r.get("ref")) for r in element.findall("nd")] if kind == "way" else []
        if kind == "relation":
            refs = [(r.get("type"), r.get("ref")) for r in element.findall("member")]
        for ref in refs:
            if ref[0] not in ("node", "way", "relation") or not ref[1]:
                raise ValueError(f"Malformed OSM reference in {kind}/{ident}")
            if complete and ref not in objects:
                raise ValueError(f"Incomplete OSM {kind}/{ident}: missing {ref[0]}/{ref[1]}")
    return root


def validate_osm(path):
    """Return XML root only after all way AND relation references are present."""
    try:
        return _validate_root(ET.parse(Path(path)).getroot())
    except ET.ParseError as exc:
        raise ValueError(f"Malformed/incomplete OSM XML: {path}") from exc


def _query(box, timeout):
    w, s, e, n = box
    bounds = ",".join(format(v, ".10f") for v in (s, w, n, e))
    # Explicit parent multipolygons preserve e.g. a building whose boundary
    # way intersects the crop. >> recursively completes nested relations.
    return (f"[out:xml][timeout:{max(1, int(timeout))}];"
            f"(node({bounds});way({bounds});relation[type=multipolygon]({bounds});)->.seed;"
            "(.seed;relation(bw.seed)[type=multipolygon];);(._;>>;);out meta;")


def _retry_delay(error, attempt):
    value = error.headers.get("Retry-After") if getattr(error, "headers", None) else None
    if value:
        try:
            delay = float(value)
        except ValueError:
            try:
                when = email.utils.parsedate_to_datetime(value)
                if when.tzinfo is None:
                    when = when.replace(tzinfo=dt.timezone.utc)
                delay = (when - dt.datetime.now(dt.timezone.utc)).total_seconds()
            except (TypeError, ValueError, OverflowError) as exc:
                raise RuntimeError("Server returned unreadable Retry-After; rerun later") from exc
        if not math.isfinite(delay):
            raise RuntimeError("Server returned invalid Retry-After; rerun later")
        if delay > 60:
            raise RuntimeError(f"Server requests Retry-After={math.ceil(delay)} seconds; rerun later. "
                               "No alternate endpoint will bypass its rate limit.") from error
        return max(0, delay)
    # Main-instance guidance requests a 30-second pause after rate limiting.
    # Never immediately re-enter the queue without a server Retry-After.
    return max(30, min(2 ** attempt, 30)) if getattr(error, "code", None) == 429 else min(2 ** attempt, 30)


def _ssl_context():
    """Keep system/SSL_CERT_FILE trust and add certifi, never disable checking."""
    context = ssl.create_default_context()
    try:
        import certifi
    except ImportError:
        # System roots remain verified if this optional transport dependency has
        # not yet been installed; the geo extra includes it for portable setup.
        return context
    context.load_verify_locations(cafile=certifi.where())
    return context


def _certificate_error(error):
    raise RuntimeError("OSM TLS certificate verification failed; no insecure retry was made. "
                       "Install the geo dependencies (including certifi), or configure a trusted "
                       "CA through SSL_CERT_FILE. Do not disable certificate/hostname verification.") from error


def _request(request, attempts, timeout):
    """Bounded retries, serial, same endpoint; interrupted reads never publish."""
    context = _ssl_context()
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=timeout, context=context) as response:
                chunks, size = [], 0
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > MAX_RESPONSE_BYTES:
                        raise ValueError("OSM response exceeds 64 MiB; use a smaller region or offline extract")
                    chunks.append(chunk)
                return b"".join(chunks)
        except ssl.SSLCertVerificationError as exc:
            _certificate_error(exc)
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504):
                raise
            delay = _retry_delay(exc, attempt)
            if attempt + 1 == attempts:
                raise RuntimeError(f"OSM download failed after {attempts} attempts (HTTP {exc.code}); rerun later") from exc
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError,
                http.client.IncompleteRead, http.client.RemoteDisconnected) as exc:
            if isinstance(getattr(exc, "reason", None), ssl.SSLCertVerificationError):
                _certificate_error(exc)
            if attempt + 1 == attempts:
                raise RuntimeError(f"OSM download interrupted after {attempts} attempts; rerun later") from exc
            delay = min(2 ** attempt, 30)
        print(f"OSM request temporarily failed; retry {attempt+2}/{attempts} in {delay:g}s", flush=True)
        time.sleep(delay)
    raise AssertionError("unreachable")


def _merge_into(objects, root):
    for key, element in _objects(root).items():
        if key in objects and _fingerprint(objects[key]) != _fingerprint(element):
            raise ValueError(f"Conflicting OSM {key[0]}/{key[1]} versions/content between extracts. "
                             "Use a fresh cache and rerun, or a single regional snapshot.")
        objects[key] = element


def _assemble(objects):
    root = ET.Element("osm", version="0.6", generator="bev-osm-verified-merge")
    order = {"node": 0, "way": 1, "relation": 2}
    for key in sorted(objects, key=lambda k: (order[k[0]], int(k[1]))):
        root.append(objects[key])
    return root


def _api_download(box, attempts, timeout):
    # The editing API is an explicit small-extract option, never fallback from
    # Overpass. Route/boundary relations are unrelated to six-layer rendering.
    url = OSM_API_ENDPOINT + "/map?" + urllib.parse.urlencode({"bbox": ",".join(map(str, box))})
    root = ET.fromstring(_request(urllib.request.Request(url, headers=HEADERS), attempts, timeout))
    _validate_root(root, complete=False)
    for rel in list(root.findall("relation")):
        if not any(t.get("k") == "type" and t.get("v") == "multipolygon" for t in rel.findall("tag")):
            root.remove(rel)
    objects, requests, fetched = _objects(root), [url], set()
    while True:
        missing = []
        for (kind, ident), element in list(objects.items()):
            refs = [("node", n.get("ref")) for n in element.findall("nd")] if kind == "way" else []
            if kind == "relation":
                refs = [(m.get("type"), m.get("ref")) for m in element.findall("member")]
            absent = [ref for ref in refs if ref not in objects]
            if absent:
                missing.append(((kind, ident), absent))
        if not missing:
            break
        parent, refs = sorted(missing)[0]
        kind, ident = parent if parent not in fetched else refs[0]
        if (kind, ident) in fetched or len(fetched) >= MAX_API_FOLLOWUPS:
            raise ValueError("Editing API extract needs too many/incomplete relation/full requests; use Overpass or offline XML")
        fetched.add((kind, ident))
        extra = f"{OSM_API_ENDPOINT}/{kind}/{ident}" + ("/full" if kind != "node" else "")
        response = ET.fromstring(_request(urllib.request.Request(extra, headers=HEADERS), attempts, timeout))
        _validate_root(response, complete=False)
        _merge_into(objects, response)
        requests.append(extra)
    return _assemble(objects), requests


def _atomic_bytes(path, data, *, validate=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name + ".", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if validate:
            validate_osm(temporary)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write_json(path, value):
    _atomic_bytes(path, (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode())


def _source_path(path):
    return Path(path).with_suffix(".source.json")


def _load_cached(path, key):
    try:
        metadata = json.loads(_source_path(path).read_text())
        if not isinstance(metadata, dict) or metadata.get("cache_key") != key or metadata.get("sha256") != _digest(path):
            return None
        validate_osm(path)
        return metadata
    except (OSError, ValueError, ET.ParseError, TypeError):
        return None


def download_osm(bbox, out, provider="overpass", endpoint=DEFAULT_ENDPOINT, *,
                 cache_dir=None, attempts=3, timeout=180, offline=False):
    """Download one small complete extract; reuse only checksum-verified XML.

    ``offline=True`` never opens a network connection and fails on cache miss.
    Existing verified output is also a cache. Metadata is ``*.source.json``.
    Larger regions must use ``download_region_osm`` or a regional dump.
    """
    box, out = _bbox(bbox), Path(out)
    if provider not in ("overpass", "osm-api"):
        raise ValueError("provider must be overpass or osm-api")
    if isinstance(attempts, bool) or not isinstance(attempts, int) or not 1 <= attempts <= 10:
        raise ValueError("attempts must be an integer in [1, 10]")
    if not math.isfinite(float(timeout)) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    if max(box[2] - box[0], box[3] - box[1]) > 0.020000001:
        raise ValueError("Single OSM bbox exceeds 0.02 degrees per side; use download_region_osm or a regional extract")
    actual_endpoint = endpoint if provider == "overpass" else OSM_API_ENDPOINT
    parsed = urllib.parse.urlsplit(actual_endpoint)
    if parsed.scheme not in ("https", "http") or not parsed.netloc or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("OSM endpoint must be an HTTP(S) URL without credentials/query/fragment")
    query = _query(box, timeout) if provider == "overpass" else None
    identity = dict(schema_version=1, provider=provider, endpoint=actual_endpoint, bbox=box, query=query)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    cache_path = Path(cache_dir) / (key + ".osm") if cache_dir is not None else None
    for candidate in (out, cache_path):
        if candidate is None:
            continue
        cached = _load_cached(candidate, key)
        if cached is not None:
            print(f"OSM cache verified: {box}", flush=True)
            if candidate != out:
                _atomic_bytes(out, candidate.read_bytes(), validate=True)
                _write_json(_source_path(out), {**cached, "cache_reused_utc": _utc()})
            return out
    if offline:
        raise FileNotFoundError(f"Offline OSM cache miss or invalid checksum for {box}; no network request made")
    if provider == "overpass":
        request = urllib.request.Request(actual_endpoint, data=urllib.parse.urlencode({"data": query}).encode(),
            headers={**HEADERS, "Content-Type": "application/x-www-form-urlencoded"}, method="POST")
        root = ET.fromstring(_request(request, attempts, timeout))
        requests = [actual_endpoint]
    else:
        root, requests = _api_download(box, attempts, timeout)
    _validate_root(root)
    data = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    versions = sorted((kind, ident, element.get("version")) for (kind, ident), element in _objects(root).items())
    meta = root.find("meta")
    metadata = {**identity, "cache_key": key, "coverage_boxes": [box], "requests": requests,
        "retrieved_utc": _utc(), "osm_base": meta.get("osm_base") if meta is not None else root.get("timestamp"),
        "sha256": hashlib.sha256(data).hexdigest(), "attribution": ATTRIBUTION, "license": "ODbL-1.0",
        "license_url": LICENSE_URL, "object_count": len(versions),
        "object_versions_sha256": hashlib.sha256(json.dumps(versions).encode()).hexdigest(),
        "note": "Current OSM weak reference; not contemporaneous survey GT. Coverage is requested bbox; completeness is referential, not survey completeness."}
    if cache_path is not None:
        _atomic_bytes(cache_path, data, validate=True)
        _write_json(_source_path(cache_path), metadata)
    _atomic_bytes(out, data, validate=True)
    _write_json(_source_path(out), metadata)
    return out


def _tiles(boxes):
    # Global fixed grid clusters nearby trajectory frames; no bbox spanning
    # disconnected cities is ever requested. Positive-area intersection only.
    cells = set()
    for box in boxes:
        w, s, e, n = _bbox(box)
        ix0, iy0 = math.floor(w / TILE_DEGREES), math.floor(s / TILE_DEGREES)
        ix1, iy1 = math.ceil(e / TILE_DEGREES) - 1, math.ceil(n / TILE_DEGREES) - 1
        if (ix1 - ix0 + 1) * (iy1 - iy0 + 1) > MAX_TILES:
            raise ValueError(f"Region exceeds {MAX_TILES} small tiles; use a regional OSM extract")
        cells.update((ix, iy) for ix in range(ix0, ix1 + 1) for iy in range(iy0, iy1 + 1))
        if len(cells) > MAX_TILES:
            raise ValueError(f"Trajectory exceeds {MAX_TILES} small tiles; use a regional OSM extract")
    return [[round(ix * TILE_DEGREES, 10), round(iy * TILE_DEGREES, 10),
             round((ix + 1) * TILE_DEGREES, 10), round((iy + 1) * TILE_DEGREES, 10)]
            for ix, iy in sorted(cells)]


def boxes_cover_bbox(boxes, bbox):
    """Exact rectangle-union coverage (within 1e-10 degrees), including holes."""
    w, s, e, n = _bbox(bbox)
    clipped = [(max(w, a), max(s, b), min(e, c), min(n, d)) for a, b, c, d in map(_bbox, boxes)
               if c > w and a < e and d > s and b < n]
    if not clipped:
        return False
    xs = sorted({w, e, *(v for box in clipped for v in (box[0], box[2]))})
    tolerance = 1e-10
    for left, right in zip(xs, xs[1:]):
        if right - left <= tolerance:
            continue
        middle = (left + right) / 2
        intervals = sorted((b, d) for a, b, c, d in clipped if a <= middle <= c)
        covered = s
        for bottom, top in intervals:
            if bottom > covered + tolerance:
                return False
            covered = max(covered, top)
        if covered < n - tolerance:
            return False
    return True


def download_region_osm(boxes, out, **kwargs):
    """Download/merge bounded trajectory tiles, sequentially, with exact scope.

    Stops on inconsistent object versions/content rather than silently mixing
    snapshots. Per-tile timestamps are recorded, never called one snapshot.
    """
    boxes = [_bbox(b) for b in boxes]
    if not boxes:
        raise ValueError("At least one coverage bbox is required")
    tiles, out = _tiles(boxes), Path(out)
    if kwargs.get("provider", "overpass") == "osm-api" and len(tiles) > 4:
        raise ValueError("Editing API is limited to at most four tiny tiles; use Overpass or a regional extract")
    cache_dir = kwargs.get("cache_dir")
    kwargs["cache_dir"] = Path(cache_dir) if cache_dir is not None else out.parent / ".osm-cache"
    # Temporary outputs disappear on failure; validated cache survives so a
    # cancelled region can be resumed without re-requesting successful tiles.
    out.parent.mkdir(parents=True, exist_ok=True)
    objects, sources = {}, []
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".osm-tiles-") as temporary:
        for index, box in enumerate(tiles):
            print(f"OSM tile {index+1}/{len(tiles)}: {box}", flush=True)
            path = download_osm(box, Path(temporary) / f"{index:04d}.osm", **kwargs)
            _merge_into(objects, validate_osm(path))
            sources.append(json.loads(_source_path(path).read_text()))
    root = _assemble(objects)
    _validate_root(root)
    data = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    _atomic_bytes(out, data, validate=True)
    _write_json(_source_path(out), dict(schema_version=1, provider="serial_tiled_merge",
        requested_boxes=boxes, coverage_boxes=tiles, tile_degrees=TILE_DEGREES, sources=sources,
        retrieved_utc=_utc(), sha256=hashlib.sha256(data).hexdigest(),
        attribution=ATTRIBUTION, license="ODbL-1.0", license_url=LICENSE_URL,
        object_count=len(objects),
        note="Coverage is the union of coverage_boxes, not their bounding rectangle. "
             "Per-tile osm_base timestamps may differ; this is not one synchronized snapshot. "
             "All duplicate object versions/content were checked, and all references are present."))
    return out

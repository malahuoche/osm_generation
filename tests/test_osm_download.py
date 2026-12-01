"""Offline HTTP mocks: downloading must never silently publish partial GT."""

import datetime as dt
import email.utils
import hashlib
import http.client
import io
import json
from pathlib import Path
import ssl
import tempfile
import unittest
from unittest.mock import patch
import urllib.error
import urllib.parse
import xml.etree.ElementTree as ET

from bev_osm.datasets import osm_download as osm


BOX = [8.4001, 49.0001, 8.401, 49.001]
XML = b'''<osm version="0.6"><meta osm_base="2026-12-01T00:00:00Z"/>
<node id="1" version="1" lat="49" lon="8.4"/>
<node id="2" version="1" lat="49.001" lon="8.401"/>
<way id="10" version="2"><nd ref="1"/><nd ref="2"/><tag k="building" v="yes"/></way>
<relation id="20" version="3"><member type="way" ref="10" role="outer"/><tag k="type" v="multipolygon"/></relation>
</osm>'''


def response(data=XML):
    return io.BytesIO(data)


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.out = self.root / "out.osm"
        self.cache = self.root / "cache"

    def metadata(self, path=None):
        return json.loads((path or self.out).with_suffix(".source.json").read_text())

    @patch.object(osm.urllib.request, "urlopen")
    def test_post_complete_provenance_and_valid_output(self, opened):
        opened.return_value = response()
        self.assertEqual(osm.download_osm(BOX, self.out), self.out)
        request = opened.call_args.args[0]
        self.assertEqual(request.get_method(), "POST")
        query = urllib.parse.parse_qs(request.data.decode())["data"][0]
        self.assertIn("relation(bw.seed)[type=multipolygon]", query)
        self.assertIn("(._;>>;)", query)
        self.assertIn("49.0001000000,8.4001000000,49.0010000000,8.4010000000", query)
        self.assertEqual(osm.validate_osm(self.out).tag, "osm")
        meta = self.metadata()
        self.assertEqual(meta["coverage_boxes"], [BOX])
        self.assertEqual(meta["osm_base"], "2026-12-01T00:00:00Z")
        self.assertEqual(meta["sha256"], hashlib.sha256(self.out.read_bytes()).hexdigest())
        self.assertEqual(meta["license"], "ODbL-1.0")
        self.assertIn("OpenStreetMap contributors", meta["attribution"])

    @patch.object(osm.time, "sleep")
    @patch.object(osm.urllib.request, "urlopen")
    def test_429_retry_after_same_endpoint(self, opened, sleep):
        opened.side_effect = [urllib.error.HTTPError(osm.DEFAULT_ENDPOINT, 429, "busy", {"Retry-After": "2"}, None), response()]
        osm.download_osm(BOX, self.out)
        sleep.assert_called_once_with(2)
        self.assertEqual(opened.call_count, 2)
        self.assertEqual({c.args[0].full_url for c in opened.call_args_list}, {osm.DEFAULT_ENDPOINT})

    @patch.object(osm.time, "sleep")
    @patch.object(osm.urllib.request, "urlopen")
    def test_429_without_retry_after_waits_30_seconds(self, opened, sleep):
        opened.side_effect = [urllib.error.HTTPError("url", 429, "busy", {}, None), response()]
        osm.download_osm(BOX, self.out)
        sleep.assert_called_once_with(30)

    def test_tls_context_keeps_verification_and_adds_certifi_roots(self):
        import certifi
        context = osm._ssl_context()
        self.assertTrue(context.check_hostname)
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
        with patch.object(osm.ssl, "create_default_context") as create:
            osm._ssl_context()
            create.assert_called_once_with()
            create.return_value.load_verify_locations.assert_called_once_with(cafile=certifi.where())
            self.assertNotIn("verify_mode", vars(create.return_value))
            self.assertNotIn("check_hostname", vars(create.return_value))

    @patch.object(osm.time, "sleep")
    @patch.object(osm.urllib.request, "urlopen")
    def test_tls_failure_is_never_retried_or_disabled(self, opened, sleep):
        for exception in [ssl.SSLCertVerificationError("untrusted issuer"),
                          urllib.error.URLError(ssl.SSLCertVerificationError("untrusted issuer"))]:
            with self.subTest(exception=exception):
                opened.reset_mock()
                opened.side_effect = exception
                with self.assertRaisesRegex(RuntimeError, "SSL_CERT_FILE"):
                    osm.download_osm(BOX, self.out, attempts=3)
                self.assertEqual(opened.call_count, 1)
                context = opened.call_args.kwargs["context"]
                self.assertTrue(context.check_hostname)
                self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
                sleep.assert_not_called()
                self.assertFalse(self.out.exists())

    @patch.object(osm.time, "sleep")
    @patch.object(osm.urllib.request, "urlopen")
    def test_retry_after_more_than_60_stops(self, opened, sleep):
        opened.side_effect = urllib.error.HTTPError(osm.DEFAULT_ENDPOINT, 503, "busy", {"Retry-After": "61"}, None)
        with self.assertRaisesRegex(RuntimeError, "rerun later"):
            osm.download_osm(BOX, self.out)
        self.assertEqual(opened.call_count, 1)
        sleep.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_retry_after_http_date(self):
        date = email.utils.format_datetime(dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=20))
        error = urllib.error.HTTPError("url", 429, "busy", {"Retry-After": date}, None)
        self.assertTrue(18 <= osm._retry_delay(error, 0) <= 20)

    @patch.object(osm.time, "sleep")
    @patch.object(osm.urllib.request, "urlopen")
    def test_bounded_network_and_504_retry(self, opened, sleep):
        opened.side_effect = [urllib.error.URLError("disconnected"),
                             urllib.error.HTTPError("url", 504, "busy", {}, None), response()]
        osm.download_osm(BOX, self.out, attempts=3)
        self.assertEqual(opened.call_count, 3)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [1, 2])

    @patch.object(osm.time, "sleep")
    @patch.object(osm.urllib.request, "urlopen")
    def test_transient_http_gateway_errors_are_retried(self, opened, sleep):
        opened.side_effect = [urllib.error.HTTPError("url", 502, "gateway", {}, None),
                             urllib.error.HTTPError("url", 500, "upstream", {}, None), response()]
        osm.download_osm(BOX, self.out)
        self.assertEqual(opened.call_count, 3)
        self.assertTrue(self.out.is_file())

    @patch.object(osm.time, "sleep")
    @patch.object(osm.urllib.request, "urlopen")
    def test_network_failure_keeps_existing_output(self, opened, sleep):
        self.out.write_bytes(XML)
        opened.side_effect = urllib.error.URLError("disconnected")
        with self.assertRaisesRegex(RuntimeError, "after 2 attempts"):
            osm.download_osm(BOX, self.out, attempts=2)
        self.assertEqual(self.out.read_bytes(), XML)
        self.assertFalse(self.out.with_suffix(".source.json").exists())

    @patch.object(osm.urllib.request, "urlopen")
    def test_not_found_is_not_retried(self, opened):
        opened.side_effect = urllib.error.HTTPError("url", 404, "missing", {}, None)
        with self.assertRaises(urllib.error.HTTPError):
            osm.download_osm(BOX, self.out)
        self.assertEqual(opened.call_count, 1)

    @patch.object(osm.urllib.request, "urlopen")
    def test_keyboard_interrupt_leaves_no_output_or_temp(self, opened):
        opened.side_effect = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            osm.download_osm(BOX, self.out, cache_dir=self.cache)
        self.assertFalse(self.out.exists())
        self.assertEqual(list(self.root.rglob("*.tmp")), [])

    @patch.object(osm.time, "sleep")
    @patch.object(osm.urllib.request, "urlopen")
    def test_truncated_http_read_is_retried(self, opened, sleep):
        class Interrupted(io.BytesIO):
            def read(self, size=-1):
                raise http.client.IncompleteRead(b"<osm", 100)
        opened.side_effect = [Interrupted(), response()]
        osm.download_osm(BOX, self.out)
        self.assertEqual(opened.call_count, 2)

    @patch.object(osm.urllib.request, "urlopen")
    def test_invalid_or_incomplete_osm_never_published(self, opened):
        bad_xmls = [b"<html>error</html>", b"<osm><remark>timeout</remark></osm>",
                    XML.replace(b'<nd ref="2"/>', b'<nd ref="99"/>'),
                    XML.replace(b'ref="10" role="outer"', b'ref="99" role="outer"'),
                    XML[:-10]]
        for data in bad_xmls:
            with self.subTest(data=data):
                opened.return_value = response(data)
                with self.assertRaises((ValueError, ET.ParseError)):
                    osm.download_osm(BOX, self.out)
                self.assertFalse(self.out.exists())
                self.assertFalse(self.out.with_suffix(".source.json").exists())

    @patch.object(osm.urllib.request, "urlopen")
    def test_cache_checksum_and_offline_reuse(self, opened):
        opened.return_value = response()
        osm.download_osm(BOX, self.out, cache_dir=self.cache)
        second = self.root / "second.osm"
        osm.download_osm(BOX, second, cache_dir=self.cache, offline=True)
        osm.download_osm(BOX, self.out, offline=True)
        self.assertEqual(opened.call_count, 1)
        self.assertEqual(self.out.read_bytes(), second.read_bytes())
        self.assertIn("cache_reused_utc", self.metadata(second))

    @patch.object(osm.urllib.request, "urlopen")
    def test_corrupt_cache_redownload_and_offline_miss(self, opened):
        opened.return_value = response()
        osm.download_osm(BOX, self.out, cache_dir=self.cache)
        cached = next(self.cache.glob("*.osm"))
        cached.write_bytes(b"corrupted")
        new = self.root / "second.osm"
        with self.assertRaisesRegex(FileNotFoundError, "Offline OSM cache miss"):
            osm.download_osm(BOX, new, cache_dir=self.cache, offline=True)
        self.assertEqual(opened.call_count, 1)
        opened.return_value = response()
        osm.download_osm(BOX, new, cache_dir=self.cache)
        self.assertEqual(opened.call_count, 2)
        osm.validate_osm(cached)

    @patch.object(osm.urllib.request, "urlopen")
    def test_different_endpoints_never_share_cache(self, opened):
        opened.side_effect = [response(), response()]
        osm.download_osm(BOX, self.out, cache_dir=self.cache)
        osm.download_osm(BOX, self.root / "second.osm", cache_dir=self.cache,
                         endpoint="https://example.org/interpreter")
        self.assertEqual(opened.call_count, 2)
        self.assertEqual(len(list(self.cache.glob("*.osm"))), 2)

    @patch.object(osm.urllib.request, "urlopen")
    def test_corrupt_metadata_is_a_cache_miss(self, opened):
        opened.return_value = response()
        osm.download_osm(BOX, self.out, cache_dir=self.cache)
        cached = next(self.cache.glob("*.source.json"))
        cached.write_text("[]")
        with self.assertRaises(FileNotFoundError):
            osm.download_osm(BOX, self.root / "second.osm", cache_dir=self.cache, offline=True)
        self.assertEqual(opened.call_count, 1)

    @patch.object(osm.urllib.request, "urlopen")
    def test_atomic_write_failure_cleans_temporary_file(self, opened):
        opened.return_value = response()
        self.out.write_bytes(XML)
        with patch.object(osm.os, "replace", side_effect=OSError("interrupted replace")):
            with self.assertRaises(OSError):
                osm.download_osm(BOX, self.out)
        self.assertEqual(self.out.read_bytes(), XML)
        self.assertEqual(list(self.root.glob("*.tmp")), [])

    @patch.object(osm.urllib.request, "urlopen")
    def test_xml_validation_all_relations_and_duplicate_ids(self, opened):
        for bad in [XML.replace(b'type="way" ref="10"', b'type="relation" ref="99"'),
                    XML.replace(b"</osm>", b'<node id="1" version="2" lat="49" lon="8.4"/></osm>')]:
            self.out.write_bytes(bad)
            with self.assertRaises(ValueError):
                osm.validate_osm(self.out)
        opened.assert_not_called()

    @patch.object(osm.urllib.request, "urlopen")
    def test_explicit_api_completes_multipolygon(self, opened):
        incomplete = b'''<osm><node id="1" version="1" lat="49" lon="8.4"/>
        <relation id="20" version="3"><member type="way" ref="10" role="outer"/><tag k="type" v="multipolygon"/></relation></osm>'''
        opened.side_effect = [response(incomplete), response()]
        osm.download_osm(BOX, self.out, provider="osm-api")
        self.assertEqual(opened.call_args_list[1].args[0].full_url, osm.OSM_API_ENDPOINT + "/relation/20/full")
        self.assertTrue(all(c.args[0].get_method() == "GET" for c in opened.call_args_list))
        osm.validate_osm(self.out)

    @patch.object(osm.urllib.request, "urlopen")
    def test_explicit_api_completes_nested_relations(self, opened):
        relation = b'<relation id="30" version="1"><member type="relation" ref="20" role="outer"/><tag k="type" v="multipolygon"/></relation>'
        initial = b'<osm><node id="1" version="1" lat="49" lon="8.4"/>' + relation + b'</osm>'
        opened.side_effect = [response(initial), response(b'<osm>' + relation + b'</osm>'), response()]
        osm.download_osm(BOX, self.out, provider="osm-api")
        self.assertEqual([c.args[0].full_url.rsplit("/", 3)[-3:] for c in opened.call_args_list[1:]],
                         [["relation", "30", "full"], ["relation", "20", "full"]])
        osm.validate_osm(self.out)

    @patch.object(osm.urllib.request, "urlopen")
    def test_region_merge_disjoint_cities_no_union_claim(self, opened):
        boxes = [BOX, [103.7801, 1.2801, 103.781, 1.281], BOX]
        opened.side_effect = lambda *a, **k: response()
        osm.download_region_osm(boxes, self.out, cache_dir=self.cache)
        meta = self.metadata()
        self.assertEqual(len(meta["coverage_boxes"]), 2)
        self.assertEqual(opened.call_count, 2)
        self.assertNotIn("bbox", meta)
        self.assertEqual(meta["object_count"], 4)
        self.assertTrue(all(osm.boxes_cover_bbox(meta["coverage_boxes"], b) for b in boxes))
        self.assertFalse(osm.boxes_cover_bbox(meta["coverage_boxes"], [8.4, 1.28, 103.781, 49.001]))
        osm.validate_osm(self.out)
        new = self.root / "offline.osm"
        osm.download_region_osm(boxes, new, cache_dir=self.cache, offline=True)
        self.assertEqual(opened.call_count, 2)

    @patch.object(osm.urllib.request, "urlopen")
    def test_region_versions_conflict_fails_without_publication(self, opened):
        opened.side_effect = [response(), response(XML.replace(b'id="1" version="1"', b'id="1" version="2"'))]
        with self.assertRaisesRegex(ValueError, "Conflicting OSM node/1"):
            osm.download_region_osm([BOX, [8.4101, 49.0001, 8.411, 49.001]], self.out)
        self.assertFalse(self.out.exists())
        self.assertEqual(list(self.root.glob(".osm-tiles-*")), [])

    def test_coverage_union_detects_interior_hole(self):
        ring = [[0, 0, 3, 1], [0, 2, 3, 3], [0, 1, 1, 2], [2, 1, 3, 2]]
        self.assertFalse(osm.boxes_cover_bbox(ring, [0, 0, 3, 3]))
        self.assertTrue(osm.boxes_cover_bbox([[0, 0, 1, 2], [1, 0, 2, 2]], [0, 0, 2, 2]))

    @patch.object(osm.urllib.request, "urlopen")
    def test_large_region_tiling_and_resource_limits(self, opened):
        tiles = osm._tiles([[8.4, 49.0, 8.43, 49.02]])
        self.assertGreater(len(tiles), 1)
        self.assertTrue(all(max(b[2]-b[0], b[3]-b[1]) < .005001 for b in tiles))
        self.assertTrue(osm.boxes_cover_bbox(tiles, [8.4, 49.0, 8.43, 49.02]))
        with self.assertRaisesRegex(ValueError, "regional OSM extract"):
            osm.download_region_osm([[0, 0, 5, 5]], self.out)
        with self.assertRaisesRegex(ValueError, "0.02 degrees"):
            osm.download_osm([8.4, 49.0, 8.5, 49.1], self.out)
        with self.assertRaisesRegex(ValueError, "at most four"):
            osm.download_region_osm([[8.4, 49, 8.43, 49.02]], self.out, provider="osm-api")
        opened.assert_not_called()

    @patch.object(osm.urllib.request, "urlopen")
    def test_bad_arguments_and_offline_miss_do_not_request(self, opened):
        for box in [[181, 0, 182, 1], [8, float("nan"), 9, 1], [8, 1, 7, 2]]:
            with self.assertRaises(ValueError):
                osm.download_osm(box, self.out)
        for args in [dict(attempts=0), dict(timeout=0), dict(provider="unknown"),
                     dict(endpoint="https://user:password@example.org")]:
            with self.assertRaises(ValueError):
                osm.download_osm(BOX, self.out, **args)
        with self.assertRaises(FileNotFoundError):
            osm.download_osm(BOX, self.out, offline=True)
        opened.assert_not_called()


if __name__ == "__main__":
    unittest.main()

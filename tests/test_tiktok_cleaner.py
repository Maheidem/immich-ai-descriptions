"""Unit tests for TikTok Video Cleaner."""

import json
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine import StateDB
from ml_gateway import MLGateway
from tiktok_cleaner import TikTokCleaner, classify_filename


def test_heuristic_matches_tiktok_patterns():
    assert classify_filename("ba476fecf6bd69140dafd893ce752e0d.mp4")[:2] == (True, False)
    assert classify_filename("SnapTik_App_738291.mp4")[:2] == (True, True)
    assert classify_filename("tiktok_funny_cat.mp4")[:2] == (True, True)
    assert classify_filename("v14044g50000daqp0fnog65kipbiktpg.mp4")[:2] == (True, False)


def test_heuristic_ignores_normal_camera_videos():
    assert classify_filename("20261205_201052.mp4")[0] is False
    assert classify_filename("VID_20250101_120000.mp4")[0] is False
    assert classify_filename("ba476fecf6bd69140dafd893ce752e0d.jpg")[0] is False


class _FakeImmich:
    def __init__(self, videos: list[dict]):
        self.api_url = "http://immich-fake/api"
        self.archived_batches: list[list[str]] = []
        self._videos = videos

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/search/metadata"):
                return httpx.Response(200, json={"assets": {"items": self._videos, "nextPage": None}})
            if request.method == "PUT" and request.url.path.endswith("/assets"):
                body = json.loads(request.content.decode())
                assert body["isArchived"] is True
                self.archived_batches.append(body["ids"])
                return httpx.Response(204)
            return httpx.Response(404)

        self.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    async def get_thumbnail(self, asset_id: str) -> bytes:
        return b"\xff\xd8\xff\xe0fakejpeg"


@pytest.mark.anyio
async def test_cleaner_dry_run_and_vlm_confirmation(tmp_path):
    db = StateDB(str(tmp_path / "state.db"))
    db.add_provider({"url": "http://llm.example.local:8123/v1", "model": "main", "api_key": "k", "enabled": 1})
    gw = MLGateway(state_db=db)

    videos = [
        {"id": "a1", "originalFileName": "ba476fecf6bd69140dafd893ce752e0d.mp4", "fileCreatedAt": "2026-12-01T10:00:00Z"},
        {"id": "a2", "originalFileName": "20261205_201052.mp4", "fileCreatedAt": "2026-12-05T10:00:00Z"},
        {"id": "a3", "originalFileName": "SnapTik_12345.mp4", "fileCreatedAt": "2026-12-06T10:00:00Z"},
    ]
    immich = _FakeImmich(videos)

    def vlm_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        assert body["reasoning_effort"] == "off"
        assert body["presence_penalty"] == 1.5
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"is_tiktok": true, "reason": "Marca d agua TikTok visivel"}'}}]})

    cleaner = TikTokCleaner(db, immich, gw, client=httpx.AsyncClient(transport=httpx.MockTransport(vlm_handler)))
    res = await cleaner.run_scan(auto_archive=False, use_vlm=True)

    assert res["scanned"] == 3
    assert res["confirmed"] == 2
    assert res["archived"] == 0
    assert immich.archived_batches == []
    assert cleaner.get_counts()["pending"] == 2

    # Archive manually
    n = await cleaner.archive_assets(["a1"])
    assert n == 1
    assert immich.archived_batches == [["a1"]]
    assert cleaner.get_counts()["archived"] == 1

    # Dismiss a3 and re-scan -> neither a1 nor a3 is re-queued
    cleaner.dismiss_asset("a3")
    res2 = await cleaner.run_scan(auto_archive=True, use_vlm=True)
    assert res2["confirmed"] == 0
    db.close()

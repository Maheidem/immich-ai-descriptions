"""Contract & unit tests for Immich ML Gateway (Phase 1 + Phase 2)."""

import io
import json
import sys
from pathlib import Path

import httpx
import pytest
from fastapi import HTTPException
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine import StateDB
from ml_gateway import MLGateway


def _make_image_bytes(fmt: str = "JPEG", size: tuple[int, int] = (64, 48)) -> bytes:
    img = Image.new("RGB", size, color=(120, 60, 30))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _make_state_db(tmp_path: Path) -> StateDB:
    db = StateDB(str(tmp_path / "state.db"))
    db.add_provider({
        "url": "http://llm.example.local:8123/v1",
        "model": "main",
        "api_key": "test-omlx-key",
        "enabled": 1,
    })
    return db


@pytest.mark.anyio
async def test_clip_visual_contract(tmp_path):
    db = _make_state_db(tmp_path)
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content.decode())
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1] * 768}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    gw = MLGateway(state_db=db, client=client)

    entries = json.dumps({"clip": {"visual": {"modelName": "ViT-B-16-SigLIP2__webli"}}})
    res = await gw.predict(entries_raw=entries, image_bytes=_make_image_bytes("PNG", (80, 60)))

    assert seen["url"] == "http://llm.example.local:8123/v1/embeddings"
    assert seen["auth"] == "Bearer test-omlx-key"
    assert seen["body"]["model"] == "embeddinggemma-2"
    assert seen["body"]["items"][0]["image"].startswith("data:image/jpeg;base64,")

    assert isinstance(res["clip"], str)
    assert len(json.loads(res["clip"])) == 768
    assert res["imageWidth"] == 80
    assert res["imageHeight"] == 60
    assert gw.metrics["clip_visual"].count == 1
    db.close()


@pytest.mark.anyio
async def test_clip_textual_contract_with_and_without_prefix(tmp_path):
    db = _make_state_db(tmp_path)
    sent_texts = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        sent_texts.append(body["items"][0]["text"])
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.2] * 768}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    gw = MLGateway(state_db=db, client=client)

    entries = json.dumps({"clip": {"textual": {"modelName": "ViT-B-16-SigLIP2__webli", "options": {"language": "pt-BR"}}}})
    res = await gw.predict(entries_raw=entries, text="gato no sofá")

    assert sent_texts[-1] == "task: search result | query: gato no sofá"
    assert len(json.loads(res["clip"])) == 768
    assert "imageWidth" not in res
    assert "imageHeight" not in res

    db.set_config("ml_embed_query_prefix", "")
    await gw.predict(entries_raw=entries, text="gato no sofá")
    assert sent_texts[-1] == "gato no sofá"
    db.close()


@pytest.mark.anyio
async def test_clip_omlx_down_returns_503_no_fallback(tmp_path):
    db = _make_state_db(tmp_path)
    called_urls = []

    def handler(request: httpx.Request) -> httpx.Response:
        called_urls.append(str(request.url))
        raise httpx.ConnectError("connection refused")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    gw = MLGateway(state_db=db, client=client)

    entries = json.dumps({"clip": {"textual": {"modelName": "ViT-B-16-SigLIP2__webli"}}})
    with pytest.raises(HTTPException) as exc:
        await gw.predict(entries_raw=entries, text="teste")

    assert exc.value.status_code == 503
    assert len(called_urls) == 1
    assert "llm.example.local" in called_urls[0]
    assert gw.metrics["clip_textual"].errors == 1
    db.close()


@pytest.mark.anyio
async def test_facial_recognition_passthrough(tmp_path):
    db = _make_state_db(tmp_path)
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        return httpx.Response(
            200,
            json={
                "facial-recognition": [{"boundingBox": {"x1": 1, "y1": 2, "x2": 3, "y2": 4}, "score": 0.99, "embedding": "[0.1]"}],
                "imageWidth": 64,
                "imageHeight": 48,
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    gw = MLGateway(state_db=db, client=client)

    entries = json.dumps({
        "facial-recognition": {
            "detection": {"modelName": "buffalo_l"},
            "recognition": {"modelName": "buffalo_l"},
        }
    })
    res = await gw.predict(entries_raw=entries, image_bytes=_make_image_bytes("JPEG", (64, 48)))

    assert seen["url"] == "http://immich_machine_learning:3003/predict"
    assert len(res["facial-recognition"]) == 1
    assert gw.metrics["facial_recognition"].count == 1
    db.close()


@pytest.mark.anyio
async def test_ocr_vlm_gated_skips_vlm_when_no_boxes(tmp_path):
    db = _make_state_db(tmp_path)
    db.set_config("ml_ocr_mode", "vlm_gated")
    called_urls = []

    def handler(request: httpx.Request) -> httpx.Response:
        called_urls.append(str(request.url))
        return httpx.Response(
            200,
            json={"ocr": {"boxes": [], "scores": []}, "imageWidth": 100, "imageHeight": 80},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    gw = MLGateway(state_db=db, client=client)

    entries = json.dumps({
        "ocr": {
            "detection": {"modelName": "LATIN__PP-OCRv5_mobile", "options": {"minScore": 0.5}},
            "recognition": {"modelName": "LATIN__PP-OCRv5_mobile", "options": {"minScore": 0.9}},
        }
    })
    res = await gw.predict(entries_raw=entries, image_bytes=_make_image_bytes("JPEG", (100, 80)))

    assert len(called_urls) == 1
    assert "immich_machine_learning" in called_urls[0]
    assert res["ocr"] == {"box": [], "text": [], "boxScore": [], "textScore": []}
    assert gw.metrics["ocr_gate_skipped"].count == 1
    assert gw.metrics["ocr_vlm"].count == 0
    db.close()


@pytest.mark.anyio
async def test_ocr_vlm_gated_calls_vlm_when_boxes_present(tmp_path):
    db = _make_state_db(tmp_path)
    db.set_config("ml_ocr_mode", "vlm_gated")
    called_urls = []

    def handler(request: httpx.Request) -> httpx.Response:
        called_urls.append(str(request.url))
        if "immich_machine_learning" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "ocr": {
                        "boxes": [[[10, 20], [90, 20], [90, 60], [10, 60]]],
                        "scores": [0.93],
                    },
                    "imageWidth": 100,
                    "imageHeight": 100,
                },
            )
        body = json.loads(request.content.decode())
        assert body["model"] == "main"
        assert body["reasoning_effort"] == "off"
        assert body["presence_penalty"] == 1.5
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Nota Fiscal\nTotal R$ 42,50"}}]},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    gw = MLGateway(state_db=db, client=client)

    entries = json.dumps({
        "ocr": {
            "detection": {"modelName": "LATIN__PP-OCRv5_mobile", "options": {"minScore": 0.5}},
            "recognition": {"modelName": "LATIN__PP-OCRv5_mobile", "options": {"minScore": 0.9}},
        }
    })
    res = await gw.predict(entries_raw=entries, image_bytes=_make_image_bytes("JPEG", (100, 100)))

    assert len(called_urls) == 2
    assert res["ocr"]["text"] == ["Nota Fiscal", "Total R$ 42,50"]
    assert len(res["ocr"]["box"]) == 16  # 8 floats * 2 lines
    assert res["ocr"]["box"][:8] == [0.1, 0.2, 0.9, 0.2, 0.9, 0.6, 0.1, 0.6]
    assert len(res["ocr"]["boxScore"]) == 2
    assert len(res["ocr"]["textScore"]) == 2
    assert gw.metrics["ocr_vlm"].count == 1
    db.close()


@pytest.mark.anyio
async def test_ocr_vlm_gated_returns_503_when_omlx_down(tmp_path):
    db = _make_state_db(tmp_path)
    db.set_config("ml_ocr_mode", "vlm_gated")
    db.set_config("ml_ocr_vlm_fallback", "false")

    def handler(request: httpx.Request) -> httpx.Response:
        if "immich_machine_learning" in str(request.url):
            return httpx.Response(
                200,
                json={"ocr": {"boxes": [[[10, 20], [90, 20], [90, 60], [10, 60]]], "scores": [0.9]}, "imageWidth": 100, "imageHeight": 100},
            )
        raise httpx.ConnectError("omlx offline")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    gw = MLGateway(state_db=db, client=client)

    entries = json.dumps({
        "ocr": {
            "detection": {"modelName": "LATIN__PP-OCRv5_mobile"},
            "recognition": {"modelName": "LATIN__PP-OCRv5_mobile"},
        }
    })
    with pytest.raises(HTTPException) as exc:
        await gw.predict(entries_raw=entries, image_bytes=_make_image_bytes("JPEG", (100, 100)))
    assert exc.value.status_code == 503
    db.close()


@pytest.mark.anyio
async def test_ocr_vlm_gated_fallback_to_upstream_when_enabled(tmp_path):
    db = _make_state_db(tmp_path)
    db.set_config("ml_ocr_mode", "vlm_gated")
    db.set_config("ml_ocr_vlm_fallback", "true")
    upstream_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal upstream_calls
        if "immich_machine_learning" in str(request.url):
            upstream_calls += 1
            if upstream_calls == 1:
                return httpx.Response(
                    200,
                    json={"ocr": {"boxes": [[[10, 20], [90, 20], [90, 60], [10, 60]]], "scores": [0.9]}, "imageWidth": 100, "imageHeight": 100},
                )
            return httpx.Response(
                200,
                json={"ocr": {"box": [0.1, 0.2, 0.9, 0.2, 0.9, 0.6, 0.1, 0.6], "text": ["fallback ok"], "boxScore": [0.9], "textScore": [0.95]}, "imageWidth": 100, "imageHeight": 100},
            )
        raise httpx.ConnectError("omlx offline")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    gw = MLGateway(state_db=db, client=client)

    entries = json.dumps({
        "ocr": {
            "detection": {"modelName": "LATIN__PP-OCRv5_mobile"},
            "recognition": {"modelName": "LATIN__PP-OCRv5_mobile"},
        }
    })
    res = await gw.predict(entries_raw=entries, image_bytes=_make_image_bytes("JPEG", (100, 100)))
    assert upstream_calls == 2
    assert res["ocr"]["text"] == ["fallback ok"]
    db.close()


@pytest.mark.anyio
async def test_ocr_gate_min_score_skips_weak_detections(tmp_path):
    db = _make_state_db(tmp_path)
    db.set_config("ml_ocr_mode", "vlm_gated")
    db.set_config("ml_ocr_gate_min_score", "0.65")
    called_urls = []

    def handler(request: httpx.Request) -> httpx.Response:
        called_urls.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "ocr": {
                    "boxes": [[[10, 20], [50, 20], [50, 40], [10, 40]]],
                    "scores": [0.48],
                },
                "imageWidth": 100,
                "imageHeight": 80,
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    gw = MLGateway(state_db=db, client=client)

    entries = json.dumps({
        "ocr": {
            "detection": {"modelName": "LATIN__PP-OCRv5_mobile"},
            "recognition": {"modelName": "LATIN__PP-OCRv5_mobile"},
        }
    })
    res = await gw.predict(entries_raw=entries, image_bytes=_make_image_bytes("JPEG", (100, 80)))
    assert len(called_urls) == 1
    assert res["ocr"] == {"box": [], "text": [], "boxScore": [], "textScore": []}
    assert gw.metrics["ocr_gate_skipped"].count == 1
    assert gw.metrics["ocr_vlm"].count == 0
    db.close()


@pytest.mark.anyio
async def test_ocr_vlm_no_text_sentinel_and_cot_filter(tmp_path):
    db = _make_state_db(tmp_path)
    db.set_config("ml_ocr_mode", "vlm_gated")
    replies = iter([
        "NO_TEXT",
        "The user wants me to transcribe readable text.\nLooking at the image: two cats on a couch.",
        "Analisando a imagem, não há nenhum texto legível.",
    ])

    def handler(request: httpx.Request) -> httpx.Response:
        if "immich_machine_learning" in str(request.url):
            return httpx.Response(
                200,
                json={"ocr": {"boxes": [[[10, 20], [90, 20], [90, 60], [10, 60]]], "scores": [0.85]}, "imageWidth": 100, "imageHeight": 100},
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": next(replies)}}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    gw = MLGateway(state_db=db, client=client)
    entries = json.dumps({
        "ocr": {
            "detection": {"modelName": "LATIN__PP-OCRv5_mobile"},
            "recognition": {"modelName": "LATIN__PP-OCRv5_mobile"},
        }
    })

    for _ in range(3):
        res = await gw.predict(entries_raw=entries, image_bytes=_make_image_bytes("JPEG", (100, 100)))
        assert res["ocr"] == {"box": [], "text": [], "boxScore": [], "textScore": []}
    db.close()

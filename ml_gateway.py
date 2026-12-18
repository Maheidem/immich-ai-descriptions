"""Immich ML Gateway (/ping, /predict) for Immich AI Hub.

Routes Immich machine-learning requests:
- clip (visual + textual) -> oMLX multimodal embeddings (e.g. embeddinggemma-2)
- facial-recognition      -> pass-through to upstream immich_machine_learning
- ocr                     -> Phase 1: pass-through to upstream immich_machine_learning
                             Phase 2: "vlm_gated" (fast PP-OCRv5 detector gate ->
                             VLM OCR on oMLX only when text regions are detected)

Never falls back to upstream immich_machine_learning for CLIP when oMLX is down
(mixing vector spaces corrupts Smart Search); returns HTTP 503 instead so Immich
pauses and retries cleanly.
"""

import asyncio
import base64
import io
import json
import logging
import os
import re
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Optional

import httpx
from fastapi import HTTPException
from PIL import Image

logger = logging.getLogger("custom-ai-desc.ml-gateway")

OCR_VLM_PROMPT = (
    "Extraia APENAS o texto realmente escrito/impresso visível nesta imagem, "
    "preservando acentos, números e quebras de linha. "
    "NÃO descreva a imagem, NÃO explique nada, NÃO use markdown. "
    "Se NÃO houver nenhum texto legível na imagem, responda EXATAMENTE: NO_TEXT"
)

DEFAULT_ML_CONFIG = {
    "ml_clip_mode": "omlx",                                # "omlx" | "passthrough"
    "ml_ocr_mode": "passthrough",                          # "passthrough" | "vlm_gated"
    "ml_embed_model": "embeddinggemma-2",
    "ml_embed_query_prefix": "task: search result | query: ",
    "ml_embed_concurrency": "2",
    "ml_embed_url": "",                                    # blank = auto-resolve from providers
    "ml_ocr_vlm_model": "main",
    "ml_ocr_vlm_concurrency": "1",
    "ml_ocr_vlm_fallback": "false",                        # "false" -> 503 on oMLX down; "true" -> local PP-OCRv5
    "ml_ocr_vlm_max_dim": "1536",
    "ml_ocr_gate_min_score": "0.65",
    "ml_upstream_url": os.environ.get("UPSTREAM_ML_URL", "http://immich_machine_learning:3003"),
}


@dataclass
class GatewaySettings:
    clip_mode: str
    ocr_mode: str
    embed_model: str
    embed_query_prefix: str
    embed_concurrency: int
    embed_url: str
    embed_api_key: str
    ocr_vlm_model: str
    ocr_vlm_concurrency: int
    ocr_vlm_fallback: bool
    ocr_vlm_max_dim: int
    ocr_gate_min_score: float
    upstream_url: str


class TaskMetrics:
    """Lightweight rolling stats for a single ML task."""

    def __init__(self, window: int = 100):
        self.count = 0
        self.errors = 0
        self.last_ms: Optional[float] = None
        self.last_error: Optional[str] = None
        self.last_ts: Optional[float] = None
        self._samples: deque[float] = deque(maxlen=window)

    def record_ok(self, elapsed_ms: float) -> None:
        self.count += 1
        self.last_ms = round(elapsed_ms, 1)
        self.last_ts = time.time()
        self._samples.append(elapsed_ms)

    def record_error(self, msg: str) -> None:
        self.errors += 1
        self.last_error = msg[:200]
        self.last_ts = time.time()

    def to_dict(self) -> dict[str, Any]:
        avg_ms = round(sum(self._samples) / len(self._samples), 1) if self._samples else None
        return {
            "count": self.count,
            "errors": self.errors,
            "last_ms": self.last_ms,
            "avg_ms": avg_ms,
            "last_error": self.last_error,
            "last_ts": self.last_ts,
        }


def _normalize_v1_url(url: str) -> str:
    url = (url or "").strip().rstrip("/")
    if not url:
        return ""
    if not url.endswith("/v1"):
        url += "/v1"
    return url


def _ensure_jpeg_and_size(image_bytes: bytes, max_dim: Optional[int] = None) -> tuple[bytes, int, int]:
    """Return (jpeg_bytes, orig_width, orig_height). Downscales copy if max_dim is set."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        orig_w, orig_h = img.size
        if orig_w == 0 or orig_h == 0:
            raise HTTPException(400, "Image has zero width or height")
        needs_resize = max_dim is not None and max(orig_w, orig_h) > max_dim
        if not needs_resize and img.format == "JPEG" and image_bytes[:3] == b"\xff\xd8\xff":
            return image_bytes, orig_w, orig_h
        work = img if img.mode == "RGB" else img.convert("RGB")
        if needs_resize:
            work = work.copy()
            work.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        work.save(buf, format="JPEG", quality=90)
        return buf.getvalue(), orig_w, orig_h


def _image_size(image_bytes: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(image_bytes)) as img:
        return img.size


def _union_normalized_box(boxes: list[Any], width: int, height: int) -> list[float]:
    """Compute a normalized 8-float quad [x1,y1,x2,y1,x2,y2,x1,y2] covering all detected boxes."""
    xs: list[float] = []
    ys: list[float] = []
    for box in boxes:
        if isinstance(box, (list, tuple)) and len(box) == 4 and isinstance(box[0], (list, tuple)):
            for pt in box:
                xs.append(float(pt[0]))
                ys.append(float(pt[1]))
    if not xs or not ys or width <= 0 or height <= 0:
        return [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
    x1 = max(0.0, min(1.0, min(xs) / width))
    y1 = max(0.0, min(1.0, min(ys) / height))
    x2 = max(0.0, min(1.0, max(xs) / width))
    y2 = max(0.0, min(1.0, max(ys) / height))
    return [x1, y1, x2, y1, x2, y2, x1, y2]


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_NO_TEXT_SENTINEL_RE = re.compile(r"^[\s`\"'\[\(]*no[_\s-]*text[\s`\"'\]\)\.\!]*$", re.IGNORECASE)
_OCR_META_NOISE_RE = re.compile(
    r"(?:"
    r"\bthe user wants(?: me)? to\b"
    r"|\blooking at the image\b"
    r"|\blet me look\b"
    r"|\bthe image (?:does not|doesn't) contain\b"
    r"|\bthe image you provided\b"
    r"|\bno (?:legible|readable|visible) text\b"
    r"|\bthere is no (?:legible|readable|visible)?\s*text\b"
    r"|\boutput is an empty string\b"
    r"|\bsince there is no (?:legible|readable)?\s*text\b"
    r"|\banalisando a imagem\b"
    r"|\bap[oó]s uma an[aá]lise\b"
    r"|\bo usu[aá]rio (?:wants|me pediu|pediu|quer|deseja|forneceu)\b"
    r"|\bthe image shows\b"
    r"|\bretornar vazio\b"
    r"|\bresposta deve ser vazia\b"
    r"|^\[?empty\]?$"
    r"|\ba imagem n[aã]o cont[eé]m\b"
    r"|\ba imagem mostra\b"
    r"|\bn[aã]o h[aá](?: nenhum)? texto\b"
    r"|\bcomo n[aã]o h[aá] texto\b"
    r"|\bretorne vazio\b"
    r")",
    re.IGNORECASE,
)


def _clean_vlm_ocr_lines(raw_text: str) -> list[str]:
    """Strip think blocks, code fences, NO_TEXT sentinel, and refusal/CoT chatter."""
    text = _THINK_BLOCK_RE.sub("", raw_text or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    if not text or _NO_TEXT_SENTINEL_RE.match(text):
        return []
    raw_lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and re.search(r"[A-Za-z0-9\u00C0-\u024F]", line)
    ]
    if not raw_lines:
        return []
    if _OCR_META_NOISE_RE.search(raw_lines[0]):
        return []
    return [
        ln for ln in raw_lines
        if not _NO_TEXT_SENTINEL_RE.match(ln) and not _OCR_META_NOISE_RE.search(ln)
    ]


class MLGateway:
    """Immich-compatible /predict router backed by oMLX + upstream immich_ml."""

    def __init__(self, state_db: Any = None, client: Optional[httpx.AsyncClient] = None):
        self.state_db = state_db
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=10.0),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )
        self._visual_sem_limit = 2
        self._visual_sem = asyncio.Semaphore(self._visual_sem_limit)
        self._vlm_ocr_sem_limit = 1
        self._vlm_ocr_sem = asyncio.Semaphore(self._vlm_ocr_sem_limit)
        self.metrics: dict[str, TaskMetrics] = {
            "clip_visual": TaskMetrics(),
            "clip_textual": TaskMetrics(),
            "facial_recognition": TaskMetrics(),
            "ocr": TaskMetrics(),
            "ocr_gate_skipped": TaskMetrics(),
            "ocr_vlm": TaskMetrics(),
        }

    def resolve_settings(self) -> GatewaySettings:
        """Read current ML gateway settings from StateDB (with env/default fallbacks)."""
        cfg = dict(DEFAULT_ML_CONFIG)
        if self.state_db is not None:
            for k, default in DEFAULT_ML_CONFIG.items():
                val = self.state_db.get_config(k, None)
                if val is not None:
                    cfg[k] = val
            raw_prefix = self.state_db.conn.execute(
                "SELECT value FROM config WHERE key = ?", ("ml_embed_query_prefix",)
            ).fetchone()
            if raw_prefix is not None and raw_prefix["value"] is not None:
                cfg["ml_embed_query_prefix"] = raw_prefix["value"]

        embed_url = _normalize_v1_url(cfg["ml_embed_url"])
        embed_api_key = os.environ.get("OMLX_API_KEY", "")

        if self.state_db is not None:
            providers = self.state_db.get_providers(enabled_only=False, include_secrets=True)
            chosen = None
            if embed_url:
                chosen = next(
                    (p for p in providers if _normalize_v1_url(p.get("url", "")) == embed_url),
                    None,
                )
            if chosen is None:
                enabled = [p for p in providers if p.get("enabled", 1)]
                chosen = enabled[0] if enabled else (providers[0] if providers else None)
            if chosen is not None:
                if not embed_url:
                    embed_url = _normalize_v1_url(chosen.get("url", ""))
                if not embed_api_key and chosen.get("api_key"):
                    embed_api_key = chosen["api_key"]

        if not embed_url:
            embed_url = _normalize_v1_url(
                os.environ.get("OMLX_EMBED_URL", "http://localhost:8123/v1")
            )

        def _int_clamped(raw: Any, default: int, lo: int, hi: int) -> int:
            try:
                return max(lo, min(hi, int(str(raw).strip())))
            except (TypeError, ValueError):
                return default

        conc = _int_clamped(cfg["ml_embed_concurrency"], 2, 1, 8)
        if conc != self._visual_sem_limit:
            self._visual_sem_limit = conc
            self._visual_sem = asyncio.Semaphore(conc)

        vlm_conc = _int_clamped(cfg["ml_ocr_vlm_concurrency"], 1, 1, 4)
        if vlm_conc != self._vlm_ocr_sem_limit:
            self._vlm_ocr_sem_limit = vlm_conc
            self._vlm_ocr_sem = asyncio.Semaphore(vlm_conc)

        max_dim = _int_clamped(cfg["ml_ocr_vlm_max_dim"], 1536, 512, 4096)
        try:
            gate_min_score = max(0.0, min(0.99, float(str(cfg["ml_ocr_gate_min_score"]).strip())))
        except (TypeError, ValueError):
            gate_min_score = 0.65
        vlm_fallback = str(cfg["ml_ocr_vlm_fallback"]).strip().lower() in ("true", "1", "yes", "on")

        return GatewaySettings(
            clip_mode=(cfg["ml_clip_mode"] or "omlx").strip().lower(),
            ocr_mode=(cfg["ml_ocr_mode"] or "passthrough").strip().lower(),
            embed_model=(cfg["ml_embed_model"] or "embeddinggemma-2").strip(),
            embed_query_prefix=cfg["ml_embed_query_prefix"],
            embed_concurrency=conc,
            embed_url=embed_url,
            embed_api_key=embed_api_key,
            ocr_vlm_model=(cfg["ml_ocr_vlm_model"] or "main").strip(),
            ocr_vlm_concurrency=vlm_conc,
            ocr_vlm_fallback=vlm_fallback,
            ocr_vlm_max_dim=max_dim,
            ocr_gate_min_score=gate_min_score,
            upstream_url=(cfg["ml_upstream_url"] or "http://immich_machine_learning:3003").strip().rstrip("/"),
        )

    async def predict(
        self,
        entries_raw: str,
        image_bytes: Optional[bytes] = None,
        text: Optional[str] = None,
    ) -> dict[str, Any]:
        try:
            entries = json.loads(entries_raw)
        except (TypeError, ValueError) as e:
            raise HTTPException(422, f"Invalid entries JSON: {e}")

        if not isinstance(entries, dict) or not entries:
            raise HTTPException(422, "No model task requested.")

        if image_bytes is None and text is None:
            raise HTTPException(400, "Either image or text must be provided")

        cfg = self.resolve_settings()
        response: dict[str, Any] = {}
        passthrough_entries: dict[str, Any] = {}

        # Route CLIP
        if "clip" in entries and cfg.clip_mode == "omlx":
            clip_result, dims = await self._handle_clip(entries["clip"], image_bytes, text, cfg)
            response["clip"] = clip_result
            if dims is not None:
                response["imageWidth"], response["imageHeight"] = dims
        elif "clip" in entries:
            passthrough_entries["clip"] = entries["clip"]

        # Route OCR
        if "ocr" in entries and cfg.ocr_mode == "vlm_gated":
            ocr_result, dims = await self._handle_ocr_vlm_gated(entries["ocr"], image_bytes, cfg)
            response["ocr"] = ocr_result
            if dims is not None:
                response["imageWidth"], response["imageHeight"] = dims
        elif "ocr" in entries:
            passthrough_entries["ocr"] = entries["ocr"]

        # Route remaining tasks (facial-recognition, etc.)
        for task_name, task_spec in entries.items():
            if task_name in ("clip", "ocr"):
                continue
            passthrough_entries[task_name] = task_spec

        if passthrough_entries:
            upstream_resp = await self._forward_upstream(
                passthrough_entries, image_bytes, text, cfg
            )
            response.update(upstream_resp)

        if image_bytes is not None and ("imageHeight" not in response or "imageWidth" not in response):
            w, h = _image_size(image_bytes)
            response["imageWidth"] = w
            response["imageHeight"] = h

        return response

    async def _handle_ocr_vlm_gated(
        self,
        ocr_spec: dict[str, Any],
        image_bytes: Optional[bytes],
        cfg: GatewaySettings,
    ) -> tuple[dict[str, Any], Optional[tuple[int, int]]]:
        if image_bytes is None:
            raise HTTPException(400, "OCR requires image bytes")

        t0 = time.monotonic()
        empty_ocr = {"box": [], "text": [], "boxScore": [], "textScore": []}

        # Stage 1: fast local text detection gate via upstream immich_machine_learning
        det_spec = ocr_spec.get("detection")
        boxes: list[Any] = []
        scores: list[float] = []
        dims: Optional[tuple[int, int]] = None

        if det_spec is not None:
            gate_resp = await self._forward_upstream(
                {"ocr": {"detection": det_spec}}, image_bytes, None, cfg, record_metrics=False
            )
            gate_ocr = gate_resp.get("ocr") or {}
            raw_boxes = gate_ocr.get("boxes") or []
            raw_scores = gate_ocr.get("scores") or []
            if "imageWidth" in gate_resp and "imageHeight" in gate_resp:
                dims = (int(gate_resp["imageWidth"]), int(gate_resp["imageHeight"]))

            if raw_boxes and raw_scores and len(raw_boxes) == len(raw_scores) and cfg.ocr_gate_min_score > 0:
                kept = [
                    (b, float(s))
                    for b, s in zip(raw_boxes, raw_scores)
                    if float(s) >= cfg.ocr_gate_min_score
                ]
                boxes = [b for b, _ in kept]
                scores = [s for _, s in kept]
            else:
                boxes = raw_boxes
                scores = raw_scores

            if not boxes:
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                self.metrics["ocr_gate_skipped"].record_ok(elapsed_ms)
                self.metrics["ocr"].record_ok(elapsed_ms)
                return empty_ocr, dims

        # Stage 2: VLM OCR on oMLX (.152)
        jpeg_bytes, orig_w, orig_h = _ensure_jpeg_and_size(image_bytes, max_dim=cfg.ocr_vlm_max_dim)
        if dims is None:
            dims = (orig_w, orig_h)
        b64 = base64.b64encode(jpeg_bytes).decode("ascii")

        headers = {"Content-Type": "application/json"}
        if cfg.embed_api_key:
            headers["Authorization"] = f"Bearer {cfg.embed_api_key}"

        body = {
            "model": cfg.ocr_vlm_model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": OCR_VLM_PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }],
            "max_tokens": 1024,
            "temperature": 0.2,
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "repetition_penalty": 1.0,
            "reasoning_effort": "off",
            "stream": False,
        }

        vlm_t0 = time.monotonic()
        try:
            async with self._vlm_ocr_sem:
                resp = await self._client.post(
                    f"{cfg.embed_url}/chat/completions",
                    headers=headers,
                    json=body,
                    timeout=120.0,
                )
            if resp.status_code != 200:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            data = resp.json()
            raw_text = data["choices"][0]["message"]["content"]
            vlm_ms = (time.monotonic() - vlm_t0) * 1000.0
            self.metrics["ocr_vlm"].record_ok(vlm_ms)
        except Exception as e:
            msg = f"oMLX VLM OCR error: {e}"
            self.metrics["ocr_vlm"].record_error(msg)
            logger.warning(msg)
            if cfg.ocr_vlm_fallback:
                logger.info("Falling back to upstream PP-OCRv5 for OCR")
                fb_resp = await self._forward_upstream({"ocr": ocr_spec}, image_bytes, None, cfg)
                fb_dims = (
                    (int(fb_resp["imageWidth"]), int(fb_resp["imageHeight"]))
                    if "imageWidth" in fb_resp and "imageHeight" in fb_resp
                    else dims
                )
                return fb_resp["ocr"], fb_dims
            self.metrics["ocr"].record_error(msg)
            raise HTTPException(503, msg)

        lines = _clean_vlm_ocr_lines(raw_text)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        self.metrics["ocr"].record_ok(elapsed_ms)

        if not lines:
            return empty_ocr, dims

        union_box = _union_normalized_box(boxes, dims[0], dims[1])
        box_score = float(max(scores)) if scores else 0.99
        return {
            "box": union_box * len(lines),
            "text": lines,
            "boxScore": [box_score] * len(lines),
            "textScore": [0.99] * len(lines),
        }, dims

    async def _handle_clip(
        self,
        clip_spec: dict[str, Any],
        image_bytes: Optional[bytes],
        text: Optional[str],
        cfg: GatewaySettings,
    ) -> tuple[str, Optional[tuple[int, int]]]:
        t0 = time.monotonic()
        headers = {"Content-Type": "application/json"}
        if cfg.embed_api_key:
            headers["Authorization"] = f"Bearer {cfg.embed_api_key}"

        if "visual" in clip_spec:
            if image_bytes is None:
                raise HTTPException(400, "Visual CLIP requires image bytes")
            metric = self.metrics["clip_visual"]
            jpeg_bytes, width, height = _ensure_jpeg_and_size(image_bytes)
            b64 = base64.b64encode(jpeg_bytes).decode("ascii")
            payload = {
                "model": cfg.embed_model,
                "items": [{"image": f"data:image/jpeg;base64,{b64}"}],
            }
            async with self._visual_sem:
                vec = await self._call_omlx_embed(cfg.embed_url, headers, payload, metric, timeout=90.0)
            metric.record_ok((time.monotonic() - t0) * 1000.0)
            return json.dumps(vec), (width, height)

        if "textual" in clip_spec:
            if text is None:
                raise HTTPException(400, "Textual CLIP requires text")
            metric = self.metrics["clip_textual"]
            query = f"{cfg.embed_query_prefix}{text}" if cfg.embed_query_prefix else text
            payload = {
                "model": cfg.embed_model,
                "items": [{"text": query}],
            }
            vec = await self._call_omlx_embed(cfg.embed_url, headers, payload, metric, timeout=30.0)
            metric.record_ok((time.monotonic() - t0) * 1000.0)
            return json.dumps(vec), None

        raise HTTPException(422, f"Unsupported clip task spec: {list(clip_spec.keys())}")

    async def _call_omlx_embed(
        self,
        embed_url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        metric: TaskMetrics,
        timeout: float,
    ) -> list[float]:
        endpoint = f"{embed_url}/embeddings"
        try:
            resp = await self._client.post(endpoint, headers=headers, json=payload, timeout=timeout)
        except httpx.HTTPError as e:
            msg = f"oMLX embeddings unreachable ({endpoint}): {e}"
            metric.record_error(msg)
            logger.warning(msg)
            raise HTTPException(503, msg)

        if resp.status_code != 200:
            msg = f"oMLX embeddings HTTP {resp.status_code}: {resp.text[:200]}"
            metric.record_error(msg)
            logger.warning(msg)
            raise HTTPException(503, msg)

        try:
            body = resp.json()
            vec = body["data"][0]["embedding"]
            if not isinstance(vec, list) or not vec:
                raise ValueError("empty embedding vector")
            return vec
        except Exception as e:
            msg = f"Invalid oMLX embeddings response: {e}"
            metric.record_error(msg)
            logger.warning(msg)
            raise HTTPException(502, msg)

    async def _forward_upstream(
        self,
        entries: dict[str, Any],
        image_bytes: Optional[bytes],
        text: Optional[str],
        cfg: GatewaySettings,
        record_metrics: bool = True,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        url = f"{cfg.upstream_url}/predict"
        data: dict[str, str] = {"entries": json.dumps(entries)}
        if text is not None:
            data["text"] = text
        files = {"image": ("image.jpg", image_bytes, "application/octet-stream")} if image_bytes is not None else None

        metric_keys = []
        if record_metrics:
            if "facial-recognition" in entries:
                metric_keys.append("facial_recognition")
            if "ocr" in entries:
                metric_keys.append("ocr")
            if "clip" in entries:
                metric_keys.append("clip_visual" if "visual" in entries["clip"] else "clip_textual")

        try:
            resp = await self._client.post(url, data=data, files=files, timeout=120.0)
        except httpx.TimeoutException as e:
            msg = f"Upstream ML timeout ({url}) — model may be compiling on GPU: {e}"
            for k in metric_keys:
                self.metrics[k].record_error(msg)
            logger.warning(msg)
            raise HTTPException(504, msg)
        except httpx.HTTPError as e:
            msg = f"Upstream ML unreachable ({url}): {e}"
            for k in metric_keys:
                self.metrics[k].record_error(msg)
            logger.warning(msg)
            raise HTTPException(503, msg)

        if resp.status_code != 200:
            msg = f"Upstream ML HTTP {resp.status_code}: {resp.text[:200]}"
            for k in metric_keys:
                self.metrics[k].record_error(msg)
            logger.warning(msg)
            raise HTTPException(resp.status_code, resp.text[:500])

        elapsed_ms = (time.monotonic() - t0) * 1000.0
        for k in metric_keys:
            self.metrics[k].record_ok(elapsed_ms)
        return resp.json()

    def get_stats(self) -> dict[str, Any]:
        cfg = self.resolve_settings()
        return {
            "clip_mode": cfg.clip_mode,
            "ocr_mode": cfg.ocr_mode,
            "embed_model": cfg.embed_model,
            "embed_url": cfg.embed_url,
            "embed_concurrency": cfg.embed_concurrency,
            "embed_query_prefix": cfg.embed_query_prefix,
            "ocr_vlm_model": cfg.ocr_vlm_model,
            "ocr_vlm_concurrency": cfg.ocr_vlm_concurrency,
            "ocr_vlm_fallback": cfg.ocr_vlm_fallback,
            "ocr_vlm_max_dim": cfg.ocr_vlm_max_dim,
            "ocr_gate_min_score": cfg.ocr_gate_min_score,
            "upstream_url": cfg.upstream_url,
            "has_api_key": bool(cfg.embed_api_key),
            "tasks": {k: m.to_dict() for k, m in self.metrics.items()},
        }

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

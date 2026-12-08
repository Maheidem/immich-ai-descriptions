"""TikTok Video Cleaner for Immich AI Hub.

Replaces the standalone immich-tiktok-remover container with a safer, smarter,
two-stage detector integrated into Immich AI Hub:
  1. Fast metadata/filename heuristic (32-char hex MP4s, explicit TikTok/SnapTik
     names, or TikTok CDN vid IDs).
  2. Optional VLM visual confirmation on the video thumbnail via oMLX (Qwen4
     official Non-Thinking params).

Safety: NEVER hard-deletes assets. Only archives via Immich `PUT /api/assets`
with `{"ids": [...], "isArchived": true}` (100% reversible). Defaults to
Dry-Run (review queue in UI) until Auto-Archive is explicitly enabled.
"""

import asyncio
import base64
import json
import logging
import re
from datetime import datetime
from typing import Any, Optional

import httpx

logger = logging.getLogger("custom-ai-desc.tiktok-cleaner")

HEX32_RE = re.compile(r"^[a-f0-9]{32}$", re.IGNORECASE)
TIKTOK_NAME_RE = re.compile(r"(tiktok|snaptik|ssstik|tikmate|musically)", re.IGNORECASE)
TIKTOK_CDN_RE = re.compile(r"^v\d{2}[a-z0-9]{10,}$", re.IGNORECASE)

VLM_TIKTOK_PROMPT = (
    "Analise este frame de vídeo. Ele parece ser um vídeo baixado do TikTok "
    "(marca d'água TikTok, @usuario no estilo TikTok, legenda/layout típico de vídeo curto do TikTok)? "
    "Responda APENAS um JSON válido sem markdown: "
    '{"is_tiktok": true ou false, "reason": "motivo curto em português"}'
)

DEFAULT_CLEANER_CONFIG = {
    "cleaner_enabled": "true",
    "cleaner_auto_archive": "false",
    "cleaner_use_vlm": "true",
    "cleaner_vlm_model": "main",
}


def classify_filename(filename: str) -> tuple[bool, bool, str]:
    """Return (is_candidate, high_confidence, reason).

    high_confidence=True means filename explicitly mentions TikTok/SnapTik.
    high_confidence=False means heuristic match (e.g. 32-char hex) that benefits
    from VLM thumbnail confirmation.
    """
    name = (filename or "").strip()
    if not name:
        return False, False, ""
    lower = name.lower()
    if not (lower.endswith(".mp4") or lower.endswith(".mov") or lower.endswith(".webm")):
        return False, False, ""

    stem = name.rsplit(".", 1)[0]
    if TIKTOK_NAME_RE.search(stem):
        return True, True, "Filename contains TikTok/downloader keyword"
    if HEX32_RE.match(stem):
        return True, False, "32-char hex MP4 (TikTok Android download pattern)"
    if TIKTOK_CDN_RE.match(stem):
        return True, False, "TikTok CDN video ID pattern"
    return False, False, ""


def _parse_vlm_json(raw: str) -> tuple[bool, str]:
    text = (raw or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()
    # Extract first {...} block if model added surrounding text
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        text = m.group(0)
    try:
        obj = json.loads(text)
        return bool(obj.get("is_tiktok", False)), str(obj.get("reason", ""))[:180]
    except Exception:
        lower = text.lower()
        if '"is_tiktok": true' in lower or "'is_tiktok': true" in lower:
            return True, text[:160]
        return False, f"Unparseable VLM reply: {text[:120]}"


class CleanerProgress:
    def __init__(self):
        self.running = False
        self.scanned = 0
        self.candidates = 0
        self.confirmed = 0
        self.archived = 0
        self.message = "Idle"


class TikTokCleaner:
    """Scans Immich videos for TikTok downloads and queues or archives them."""

    def __init__(self, state_db: Any, immich: Any, ml_gateway: Any, client: Optional[httpx.AsyncClient] = None):
        self.state_db = state_db
        self.immich = immich
        self.ml_gateway = ml_gateway
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=60.0)
        self.progress = CleanerProgress()
        self._stop = asyncio.Event()
        self._ensure_table()

    def _ensure_table(self) -> None:
        self.state_db.conn.execute("""
            CREATE TABLE IF NOT EXISTS cleaner_items (
                asset_id TEXT PRIMARY KEY,
                filename TEXT,
                file_created_at TEXT,
                match_reason TEXT,
                vlm_confirmed INTEGER DEFAULT 0,
                vlm_reason TEXT,
                status TEXT DEFAULT 'pending',
                detected_at TEXT,
                acted_at TEXT
            )
        """)
        self.state_db.conn.commit()

    def stop(self) -> None:
        self._stop.set()

    def get_counts(self) -> dict[str, int]:
        rows = self.state_db.conn.execute(
            "SELECT status, count(*) FROM cleaner_items GROUP BY status"
        ).fetchall()
        counts = {"pending": 0, "archived": 0, "dismissed": 0}
        for r in rows:
            counts[r[0]] = r[1]
        return counts

    def get_items(self, status: str = "pending", limit: int = 50) -> list[dict[str, Any]]:
        rows = self.state_db.conn.execute(
            "SELECT asset_id, filename, file_created_at, match_reason, vlm_confirmed, vlm_reason, status, detected_at, acted_at "
            "FROM cleaner_items WHERE status = ? ORDER BY detected_at DESC LIMIT ?",
            (status, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def _known_ids(self) -> set[str]:
        rows = self.state_db.conn.execute("SELECT asset_id FROM cleaner_items").fetchall()
        return {r[0] for r in rows}

    async def _confirm_with_vlm(self, asset_id: str, model: str) -> tuple[bool, str]:
        thumb = await self.immich.get_thumbnail(asset_id)
        if not thumb:
            return False, "No thumbnail available"
        cfg = self.ml_gateway.resolve_settings()
        headers = {"Content-Type": "application/json"}
        if cfg.embed_api_key:
            headers["Authorization"] = f"Bearer {cfg.embed_api_key}"
        b64 = base64.b64encode(thumb).decode("ascii")
        # Canonical Qwen4 Non-Thinking payload (docs/model-params/qwen4.md)
        body = {
            "model": model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": VLM_TIKTOK_PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }],
            "max_tokens": 120,
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "repetition_penalty": 1.0,
            "reasoning_effort": "off",
            "stream": False,
        }
        try:
            r = await self._client.post(f"{cfg.embed_url}/chat/completions", headers=headers, json=body, timeout=60.0)
            if r.status_code != 200:
                return False, f"VLM HTTP {r.status_code}"
            raw = r.json()["choices"][0]["message"]["content"]
            return _parse_vlm_json(raw)
        except Exception as e:
            return False, f"VLM error: {e}"

    async def archive_assets(self, asset_ids: list[str]) -> int:
        if not asset_ids:
            return 0
        r = await self.immich.client.put(
            f"{self.immich.api_url}/assets",
            json={"ids": asset_ids, "isArchived": True},
        )
        r.raise_for_status()
        now = datetime.now().isoformat()
        for aid in asset_ids:
            self.state_db.conn.execute(
                "UPDATE cleaner_items SET status = 'archived', acted_at = ? WHERE asset_id = ?",
                (now, aid),
            )
        self.state_db.conn.commit()
        return len(asset_ids)

    def dismiss_asset(self, asset_id: str) -> None:
        now = datetime.now().isoformat()
        self.state_db.conn.execute(
            "UPDATE cleaner_items SET status = 'dismissed', acted_at = ? WHERE asset_id = ?",
            (now, asset_id),
        )
        self.state_db.conn.commit()

    async def run_scan(self, auto_archive: Optional[bool] = None, use_vlm: Optional[bool] = None, max_vlm_checks: int = 100) -> dict[str, int]:
        """Scan non-archived Immich videos for TikTok downloads."""
        self._stop.clear()
        self.progress = CleanerProgress()
        self.progress.running = True
        self.progress.message = "Fetching video list from Immich..."

        if auto_archive is None:
            auto_archive = self.state_db.get_config("cleaner_auto_archive", "false").lower() == "true"
        if use_vlm is None:
            use_vlm = self.state_db.get_config("cleaner_use_vlm", "true").lower() == "true"
        vlm_model = self.state_db.get_config("cleaner_vlm_model", "main") or "main"

        known = self._known_ids()
        to_archive: list[str] = []
        vlm_checked = 0
        page = 1

        try:
            while not self._stop.is_set():
                r = await self.immich.client.post(
                    f"{self.immich.api_url}/search/metadata",
                    json={"type": "VIDEO", "isArchived": False, "size": 500, "page": page},
                )
                r.raise_for_status()
                assets_block = r.json().get("assets") or {}
                items = assets_block.get("items") or []
                if not items:
                    break

                for a in items:
                    if self._stop.is_set():
                        break
                    self.progress.scanned += 1
                    aid = a["id"]
                    if aid in known:
                        continue
                    fname = a.get("originalFileName") or ""
                    is_cand, high_conf, reason = classify_filename(fname)
                    if not is_cand:
                        continue

                    self.progress.candidates += 1
                    vlm_ok = True
                    vlm_reason = "High-confidence filename match"
                    if not high_conf and use_vlm:
                        if vlm_checked >= max_vlm_checks:
                            continue
                        vlm_checked += 1
                        self.progress.message = f"Checking candidate {self.progress.candidates} with VLM..."
                        vlm_ok, vlm_reason = await self._confirm_with_vlm(aid, vlm_model)
                        if not vlm_ok:
                            # Record as dismissed so we don't re-check on every daily scan
                            self.state_db.conn.execute(
                                "INSERT OR REPLACE INTO cleaner_items "
                                "(asset_id, filename, file_created_at, match_reason, vlm_confirmed, vlm_reason, status, detected_at, acted_at) "
                                "VALUES (?, ?, ?, ?, 0, ?, 'dismissed', ?, ?)",
                                (aid, fname, (a.get("fileCreatedAt") or "")[:19], reason, vlm_reason, datetime.now().isoformat(), datetime.now().isoformat()),
                            )
                            self.state_db.conn.commit()
                            known.add(aid)
                            continue

                    self.progress.confirmed += 1
                    self.state_db.conn.execute(
                        "INSERT OR REPLACE INTO cleaner_items "
                        "(asset_id, filename, file_created_at, match_reason, vlm_confirmed, vlm_reason, status, detected_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, 'pending', ?)",
                        (aid, fname, (a.get("fileCreatedAt") or "")[:19], reason, 1 if vlm_ok else 0, vlm_reason, datetime.now().isoformat()),
                    )
                    self.state_db.conn.commit()
                    known.add(aid)
                    if auto_archive:
                        to_archive.append(aid)

                if not assets_block.get("nextPage"):
                    break
                page += 1

            if auto_archive and to_archive:
                self.progress.message = f"Archiving {len(to_archive)} confirmed TikTok video(s)..."
                self.progress.archived = await self.archive_assets(to_archive)

            self.progress.message = (
                f"Done: scanned {self.progress.scanned} videos, "
                f"{self.progress.confirmed} confirmed, {self.progress.archived} archived"
            )
            return {
                "scanned": self.progress.scanned,
                "candidates": self.progress.candidates,
                "confirmed": self.progress.confirmed,
                "archived": self.progress.archived,
            }
        finally:
            self.progress.running = False

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

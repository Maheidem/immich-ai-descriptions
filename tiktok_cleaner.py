"""TikTok Video Cleaner for Immich AI Hub.

Replaces the standalone immich-tiktok-remover container with a safer, smarter,
two-stage detector integrated into Immich AI Hub:
  1. Fast metadata/filename heuristic (32-char hex MP4s, explicit TikTok/SnapTik
     names, or TikTok CDN vid IDs).
  2. Optional VLM visual confirmation on the video thumbnail via oMLX (Qwen4
     official Non-Thinking params).

Supports scanning and archiving across the primary Immich account plus any
additional configured Immich user accounts (encrypted API keys in StateDB).

Safety: NEVER hard-deletes assets. Only archives via Immich `PUT /api/assets`
with `{"ids": [...], "visibility": "archive"}` (100% reversible). Defaults to
Dry-Run (review queue in UI) until Auto-Archive is explicitly enabled.
"""

import asyncio
import base64
import json
import logging
import os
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
        self._ensure_tables()

    def _ensure_tables(self) -> None:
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
                acted_at TEXT,
                account_label TEXT DEFAULT 'Primary'
            )
        """)
        cols = {
            r[1]
            for r in self.state_db.conn.execute("PRAGMA table_info(cleaner_items)").fetchall()
        }
        if "account_label" not in cols:
            self.state_db.conn.execute(
                "ALTER TABLE cleaner_items ADD COLUMN account_label TEXT DEFAULT 'Primary'"
            )

        self.state_db.conn.execute("""
            CREATE TABLE IF NOT EXISTS cleaner_accounts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                label TEXT NOT NULL UNIQUE,
                api_key_encrypted TEXT NOT NULL,
                api_key_last4 TEXT NOT NULL,
                enabled INTEGER DEFAULT 1,
                created_at TEXT NOT NULL
            )
        """)
        self.state_db.conn.commit()

    def stop(self) -> None:
        self._stop.set()

    # ---- Multi-account management ----

    def list_accounts(self, include_secrets: bool = False) -> list[dict[str, Any]]:
        rows = self.state_db.conn.execute(
            "SELECT id, label, api_key_encrypted, api_key_last4, enabled, created_at "
            "FROM cleaner_accounts ORDER BY id ASC"
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item: dict[str, Any] = {
                "id": r["id"],
                "label": r["label"],
                "api_key_last4": r["api_key_last4"],
                "enabled": bool(r["enabled"]),
                "created_at": r["created_at"],
            }
            if include_secrets:
                item["api_key"] = self.state_db._decrypt_api_key(r["api_key_encrypted"])
            out.append(item)
        return out

    def add_account(self, label: str, api_key: str) -> int:
        label = (label or "").strip()
        api_key = (api_key or "").strip()
        if not label or not api_key:
            raise ValueError("Account label and API key are required")
        if label.lower() == "primary":
            raise ValueError("'Primary' is reserved for the default IMMICH_API_KEY account")
        enc, last4 = self.state_db._encode_api_key(api_key)
        now = datetime.now().isoformat()
        cur = self.state_db.conn.execute(
            "INSERT INTO cleaner_accounts (label, api_key_encrypted, api_key_last4, enabled, created_at) "
            "VALUES (?, ?, ?, 1, ?) "
            "ON CONFLICT(label) DO UPDATE SET api_key_encrypted=excluded.api_key_encrypted, "
            "api_key_last4=excluded.api_key_last4, enabled=1",
            (label, enc, last4, now),
        )
        self.state_db.conn.commit()
        return cur.lastrowid

    def delete_account(self, account_id: int) -> None:
        self.state_db.conn.execute("DELETE FROM cleaner_accounts WHERE id = ?", (account_id,))
        self.state_db.conn.commit()

    def _get_accounts_to_scan(self) -> list[tuple[str, Optional[str]]]:
        """Return list of (label, api_key_override). None means primary immich client."""
        accounts: list[tuple[str, Optional[str]]] = [("Primary", None)]
        seen_labels = {"primary"}
        for acc in self.list_accounts(include_secrets=True):
            if acc["enabled"] and acc.get("api_key"):
                accounts.append((acc["label"], acc["api_key"]))
                seen_labels.add(acc["label"].lower())

        # Optional env fallback: IMMICH_EXTRA_API_KEYS="User2:key2,User3:key3"
        raw_env = os.environ.get("IMMICH_EXTRA_API_KEYS", "").strip()
        if raw_env:
            for pair in raw_env.split(","):
                if ":" not in pair:
                    continue
                lbl, key = pair.split(":", 1)
                lbl, key = lbl.strip(), key.strip()
                if lbl and key and lbl.lower() not in seen_labels:
                    accounts.append((lbl, key))
                    seen_labels.add(lbl.lower())
        return accounts

    def _api_key_for_label(self, account_label: Optional[str]) -> Optional[str]:
        if not account_label or account_label == "Primary":
            return None
        for lbl, key in self._get_accounts_to_scan():
            if lbl == account_label:
                return key
        return None

    async def validate_api_key(self, api_key: str) -> dict[str, Any]:
        """Validate an Immich API key via GET /api/users/me."""
        r = await self.immich.client.get(
            f"{self.immich.api_url}/users/me",
            headers={"x-api-key": api_key.strip()},
        )
        r.raise_for_status()
        return r.json()

    async def _fetch_thumbnail(self, asset_id: str, api_key: Optional[str] = None) -> Optional[bytes]:
        if api_key is None:
            return await self.immich.get_thumbnail(asset_id)
        try:
            r = await self.immich.client.get(
                f"{self.immich.api_url}/assets/{asset_id}/thumbnail?size=preview",
                headers={"x-api-key": api_key},
            )
            r.raise_for_status()
            return r.content
        except Exception as e:
            logger.warning(f"Thumbnail failed for {asset_id} (extra account): {e}")
            return None

    async def get_thumbnail_for_asset(self, asset_id: str) -> Optional[bytes]:
        row = self.state_db.conn.execute(
            "SELECT account_label FROM cleaner_items WHERE asset_id = ?", (asset_id,)
        ).fetchone()
        label = row["account_label"] if row else None
        api_key = self._api_key_for_label(label)
        return await self._fetch_thumbnail(asset_id, api_key=api_key)

    # ---- Item queries ----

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
            "SELECT asset_id, filename, file_created_at, match_reason, vlm_confirmed, vlm_reason, "
            "status, detected_at, acted_at, COALESCE(account_label, 'Primary') AS account_label "
            "FROM cleaner_items WHERE status = ? ORDER BY detected_at DESC LIMIT ?",
            (status, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def _known_ids(self) -> set[str]:
        rows = self.state_db.conn.execute("SELECT asset_id FROM cleaner_items").fetchall()
        return {r[0] for r in rows}

    async def _confirm_with_vlm(
        self, asset_id: str, model: str, api_key: Optional[str] = None
    ) -> tuple[bool, str]:
        thumb = await self._fetch_thumbnail(asset_id, api_key=api_key)
        if not thumb:
            return False, "No thumbnail available"
        cfg = self.ml_gateway.resolve_settings()
        headers = {"Content-Type": "application/json"}
        if cfg.embed_api_key:
            headers["Authorization"] = f"Bearer {cfg.embed_api_key}"
        b64 = base64.b64encode(thumb).decode("ascii")
        # Canonical Qwen4 Non-Thinking payload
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
            "temperature": 0.2,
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

    async def archive_assets(self, asset_ids: list[str], account_label: Optional[str] = None) -> int:
        if not asset_ids:
            return 0
        # Group asset IDs by owning account so each PUT uses the right x-api-key
        grouped: dict[str, list[str]] = {}
        if account_label is not None:
            grouped[account_label] = list(asset_ids)
        else:
            placeholders = ",".join("?" for _ in asset_ids)
            rows = self.state_db.conn.execute(
                f"SELECT asset_id, COALESCE(account_label, 'Primary') AS account_label "
                f"FROM cleaner_items WHERE asset_id IN ({placeholders})",
                asset_ids,
            ).fetchall()
            label_map = {r["asset_id"]: r["account_label"] for r in rows}
            for aid in asset_ids:
                lbl = label_map.get(aid, "Primary")
                grouped.setdefault(lbl, []).append(aid)

        archived_total = 0
        now = datetime.now().isoformat()
        for lbl, ids in grouped.items():
            api_key = self._api_key_for_label(lbl)
            extra_headers = {"x-api-key": api_key} if api_key else None
            r = await self.immich.client.put(
                f"{self.immich.api_url}/assets",
                headers=extra_headers,
                json={"ids": ids, "visibility": "archive"},
            )
            r.raise_for_status()
            for aid in ids:
                self.state_db.conn.execute(
                    "UPDATE cleaner_items SET status = 'archived', acted_at = ? WHERE asset_id = ?",
                    (now, aid),
                )
            archived_total += len(ids)

        self.state_db.conn.commit()
        return archived_total

    def dismiss_asset(self, asset_id: str) -> None:
        now = datetime.now().isoformat()
        self.state_db.conn.execute(
            "UPDATE cleaner_items SET status = 'dismissed', acted_at = ? WHERE asset_id = ?",
            (now, asset_id),
        )
        self.state_db.conn.commit()

    async def run_scan(self, auto_archive: Optional[bool] = None, use_vlm: Optional[bool] = None, max_vlm_checks: int = 100) -> dict[str, int]:
        """Scan timeline (non-archived) Immich videos across all configured accounts."""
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
        to_archive_by_account: dict[str, list[str]] = {}
        vlm_checked = 0
        accounts = self._get_accounts_to_scan()

        try:
            for account_label, api_key in accounts:
                if self._stop.is_set():
                    break
                page = 1
                extra_headers = {"x-api-key": api_key} if api_key else None
                self.progress.message = f"Scanning videos ({account_label})..."

                while not self._stop.is_set():
                    r = await self.immich.client.post(
                        f"{self.immich.api_url}/search/metadata",
                        headers=extra_headers,
                        json={"type": "VIDEO", "visibility": "timeline", "size": 500, "page": page},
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
                            self.progress.message = f"Checking candidate {self.progress.candidates} ({account_label}) with VLM..."
                            vlm_ok, vlm_reason = await self._confirm_with_vlm(aid, vlm_model, api_key=api_key)
                            if not vlm_ok:
                                self.state_db.conn.execute(
                                    "INSERT OR REPLACE INTO cleaner_items "
                                    "(asset_id, filename, file_created_at, match_reason, vlm_confirmed, vlm_reason, status, detected_at, acted_at, account_label) "
                                    "VALUES (?, ?, ?, ?, 0, ?, 'dismissed', ?, ?, ?)",
                                    (aid, fname, (a.get("fileCreatedAt") or "")[:19], reason, vlm_reason, datetime.now().isoformat(), datetime.now().isoformat(), account_label),
                                )
                                self.state_db.conn.commit()
                                known.add(aid)
                                continue

                        self.progress.confirmed += 1
                        self.state_db.conn.execute(
                            "INSERT OR REPLACE INTO cleaner_items "
                            "(asset_id, filename, file_created_at, match_reason, vlm_confirmed, vlm_reason, status, detected_at, account_label) "
                            "VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?)",
                            (aid, fname, (a.get("fileCreatedAt") or "")[:19], reason, 1 if vlm_ok else 0, vlm_reason, datetime.now().isoformat(), account_label),
                        )
                        self.state_db.conn.commit()
                        known.add(aid)
                        if auto_archive:
                            to_archive_by_account.setdefault(account_label, []).append(aid)

                    if not assets_block.get("nextPage"):
                        break
                    page += 1

            if auto_archive and to_archive_by_account:
                total_to_archive = sum(len(v) for v in to_archive_by_account.values())
                self.progress.message = f"Archiving {total_to_archive} confirmed TikTok video(s)..."
                archived_count = 0
                for lbl, ids in to_archive_by_account.items():
                    archived_count += await self.archive_assets(ids, account_label=lbl)
                self.progress.archived = archived_count

            self.progress.message = (
                f"Done: scanned {self.progress.scanned} videos ({len(accounts)} account(s)), "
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

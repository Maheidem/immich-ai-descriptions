"""FastAPI web UI for Immich custom AI description generator."""

import asyncio
import base64
import json
import logging
import math
import os
import random
import time as _time
from contextlib import asynccontextmanager
from html import escape
from pathlib import Path
from typing import Optional

import httpx
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response
from fastapi.templating import Jinja2Templates

from datetime import datetime
from ml_gateway import DEFAULT_ML_CONFIG, MLGateway
from scheduler import compute_schedule
from tiktok_cleaner import DEFAULT_CLEANER_CONFIG, TikTokCleaner
from engine import (
    DEFAULT_CONFIG,
    ImmichClient,
    LLMPool,
    ProcessingEngine,
    PromptBuilder,
    StateDB,
    auth_headers,
    build_chat_body,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("custom-ai-desc")

# Bootstrap env vars (required to boot — rest lives in SQLite)
IMMICH_API_URL = os.environ.get("IMMICH_API_URL", "http://immich-server:2283/api")
IMMICH_API_KEY = os.environ.get("IMMICH_API_KEY", "")
DB_URL = os.environ.get("DB_URL", "")
DATA_DIR = os.environ.get("DATA_DIR", "/app/data")
PORT = int(os.environ.get("PORT", "8095"))

# Globals
state_db: StateDB = None
immich: ImmichClient = None
ml_gateway: MLGateway = None
cleaner: TikTokCleaner = None
_cleaner_task: asyncio.Task = None
engine: ProcessingEngine = None
_running_engine: ProcessingEngine = None  # preserve reference during active run
_task: asyncio.Task = None


def build_engine():
    """Build/rebuild processing engine from current config."""
    global engine
    config = {**DEFAULT_CONFIG, **state_db.get_all_config()}

    providers = state_db.get_providers(enabled_only=True, include_secrets=True)
    llm_pool = LLMPool(providers=providers)

    prompt_builder = PromptBuilder(template=config.get("prompt_template"))
    engine = ProcessingEngine(state_db, immich, llm_pool, prompt_builder)


def _get_active_engine() -> ProcessingEngine:
    """Return the running engine if a batch is active, otherwise the current engine."""
    if _running_engine and _task and not _task.done():
        return _running_engine
    return engine


def _migrate_old_config():
    """On first boot after upgrade: migrate old llm_endpoints config to providers table."""
    if state_db.get_providers():
        return  # already have providers
    config = state_db.get_all_config()
    endpoints_str = config.get("llm_endpoints", "")
    if not endpoints_str:
        return
    endpoints = [e.strip() for e in endpoints_str.split(",") if e.strip()]
    if not endpoints:
        return

    model = config.get("llm_model", "qwen3.5-4b")
    # Same crash class as Bug 1: these run at boot inside lifespan, so a bad
    # legacy value here would take the whole app down on startup.
    def _legacy(key, dflt, cast):
        try:
            return cast(str(config.get(key, dflt)).strip())
        except (TypeError, ValueError):
            logger.warning(f"Legacy config {key}={config.get(key)!r} invalid, using {dflt}")
            return cast(dflt)

    concurrency = _legacy("llm_concurrency", "4", int)
    timeout = _legacy("llm_timeout", "120", int)
    max_tokens = _legacy("max_tokens", "500", int)
    temperature = _legacy("temperature", "0.7", float)

    for ep in endpoints:
        state_db.add_provider({
            "url": ep,
            "model": model,
            "concurrency": concurrency,
            "timeout": timeout,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "extra_params": DEFAULT_EXTRA_PARAMS,
        })
    logger.info(f"Migrated {len(endpoints)} old endpoint(s) to providers table")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global state_db, immich, ml_gateway, cleaner
    db_path = os.path.join(DATA_DIR, "state.db")
    state_db = StateDB(db_path)

    if not state_db.has_config():
        state_db.save_defaults()

    _migrate_old_config()

    immich = ImmichClient(IMMICH_API_URL, IMMICH_API_KEY, db_url=DB_URL or None)
    ml_gateway = MLGateway(state_db=state_db)
    cleaner = TikTokCleaner(state_db=state_db, immich=immich, ml_gateway=ml_gateway)
    build_engine()

    logger.info(f"Started — Immich: {IMMICH_API_URL}, Data: {DATA_DIR}")
    scheduler = asyncio.create_task(_scheduler())
    yield

    scheduler.cancel()
    try:
        await scheduler
    except asyncio.CancelledError:
        pass
    if _task and not _task.done():
        active = _get_active_engine()
        if active:
            active.stop()
        await asyncio.sleep(1)
    if _audit_task and not _audit_task.done():
        audit_engine = _running_audit_engine or engine
        if audit_engine:
            audit_engine._stop_event.set()
        await asyncio.sleep(1)
    if cleaner:
        await cleaner.close()
    if ml_gateway:
        await ml_gateway.close()
    if immich:
        await immich.close()
    if engine and engine.llm:
        await engine.llm.close()
    if state_db:
        state_db.close()


app = FastAPI(title="Immich AI Descriptions", lifespan=lifespan)
templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))


# --- Routes ---


@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    config = {**DEFAULT_CONFIG, **(state_db.get_all_config() if state_db else {})}
    stats = state_db.get_stats() if state_db else {}
    runs = state_db.get_runs(5) if state_db else []
    recent = state_db.get_recent(20) if state_db else []
    active = _get_active_engine()
    progress = active.progress if active else None

    ml_stats = ml_gateway.get_stats() if ml_gateway else {}
    sched = _get_schedule_info()
    cleaner_cfg = {k: state_db.get_config(k, v) if state_db else v for k, v in DEFAULT_CLEANER_CONFIG.items()}
    cleaner_counts = cleaner.get_counts() if cleaner else {"pending": 0, "archived": 0, "dismissed": 0}
    return templates.TemplateResponse(request, "index.html", {
        "ml": ml_stats,
        "sched": sched,
        "cleaner_cfg": cleaner_cfg,
        "cleaner_counts": cleaner_counts,
        "config": config,
        "stats": stats,
        "runs": runs,
        "recent": recent,
        "progress": progress,
        "has_config": state_db.has_config() if state_db else False,
    })


# --- Stats & Recent polling endpoints ---


@app.get("/stats", response_class=HTMLResponse)
async def stats_partial():
    stats = state_db.get_stats() if state_db else {"done": 0, "failed": 0, "skipped": 0, "total_processed": 0}

    # Use library_count from last batch run (ground truth from Immich search API)
    row = state_db.conn.execute(
        "SELECT value FROM metadata WHERE key = 'library_count'"
    ).fetchone() if state_db else None
    library = int(row["value"]) if row else 0
    remaining = max(0, library - stats.get("total_processed", 0))

    return HTMLResponse(f"""
        <div class="glass p-5">
            <div class="font-display text-3xl font-bold text-ok stat-glow-ok">{stats.get('done', 0)}</div>
            <div class="text-txt-3 text-xs mt-2 font-mono uppercase tracking-widest">Done</div>
        </div>
        <div class="glass p-5">
            <div class="font-display text-3xl font-bold text-err stat-glow-err">{stats.get('failed', 0)}</div>
            <div class="text-txt-3 text-xs mt-2 font-mono uppercase tracking-widest">Failed</div>
        </div>
        <div class="glass p-5">
            <div class="font-display text-3xl font-bold text-warn stat-glow-warn">{stats.get('skipped', 0)}</div>
            <div class="text-txt-3 text-xs mt-2 font-mono uppercase tracking-widest">Skipped</div>
        </div>
        <div class="glass p-5">
            <div class="font-display text-3xl font-bold text-cool">{remaining}</div>
            <div class="text-txt-3 text-xs mt-2 font-mono uppercase tracking-widest">Remaining</div>
        </div>
    """)


@app.get("/recent", response_class=HTMLResponse)
async def recent_partial():
    recent = state_db.get_recent(20) if state_db else []
    if not recent:
        return HTMLResponse('<p class="text-txt-3 text-xs">No activity yet.</p>')
    rows = ""
    for a in recent:
        dot = {"done": "dot-ok", "failed": "dot-err"}.get(a["status"], "dot-warn")
        preview = escape((a.get("description_preview") or a.get("error") or "")[:80])
        dur = f'{a.get("duration_ms", 0)}ms' if a.get("duration_ms") else "-"
        model = escape(a.get("model_used") or "-")

        rows += f"""<tr>
            <td><span class="dot {dot}"></span></td>
            <td class="font-mono text-txt-2 text-xs">{a['asset_id'][:12]}...</td>
            <td class="text-xs max-w-xs truncate text-txt-2">{preview}</td>
            <td class="font-mono text-xs text-txt-3">{model}</td>
            <td class="font-mono text-xs text-txt-3">{dur}</td>
        </tr>"""

    return HTMLResponse(f"""<table class="data-table">
        <thead><tr>
            <th>Status</th><th>Asset</th><th>Preview</th><th>Model</th><th>Time</th>
        </tr></thead>
        <tbody>{rows}</tbody>
    </table>""")


# --- Settings ---

# Config values are stored as TEXT. DEFAULT_CONFIG is the source of truth for which
# keys exist, and each key's kind is inferred from the shape of its default, so a new
# numeric setting is validated/coerced without touching a hardcoded list here.
_BOOL_TRUE = {"true", "1", "on", "yes"}
_BOOL_FALSE = {"false", "0", "off", "no"}


def _config_kind(key: str):
    """bool/int/float for a key whose default looks boolean or numeric, else None
    (free-form text such as prompt_template)."""
    default = DEFAULT_CONFIG.get(key)
    if not isinstance(default, str):
        return None
    if default.strip().lower() in ("true", "false"):
        return bool
    for cast in (int, float):
        try:
            cast(default)
            return cast
        except ValueError:
            continue
    return None


# Bounds for numeric settings, applied on the way IN (_validate_config_value)
# and again on the way OUT (_num_config) so a pre-fix database cannot bypass
# them.  An upper bound matters as much as a lower one: watch_interval_hours
# with no maximum lets sleep(hours*3600) become effectively "never fire".
_CONFIG_BOUNDS = {
    "watch_interval_hours": (1, 8760),      # >=1h, <=1 year
    "min_words": (1, 10000),
    "max_words": (1, 10000),
    "max_people": (0, 100),
    "nearby_window_minutes": (0, 1440),
    "repetition_threshold": (0.0, 1.0),
    "ocr_min_score": (0.0, 1.0),
}


def _validate_config_value(key: str, raw):
    """Normalise a submitted config value; returns (value, error).

    Validating on the way IN is what keeps a blank or malformed numeric field from
    being persisted as "" / "abc" and blowing up a later int()/float() read.
    """
    kind = _config_kind(key)
    if kind is None:
        return raw, None
    text = str(raw or "").strip()
    if kind is bool:
        if text.lower() in _BOOL_TRUE:
            return "true", None
        if text.lower() in _BOOL_FALSE:
            return "false", None
        return None, "must be true or false"
    if not text:
        return None, "cannot be empty"
    try:
        value = kind(text)
    except ValueError:
        return None, ("must be a whole number" if kind is int else "must be a number")
    # float() also accepts "nan"/"inf"/"1e400"; those pass a >=0 test and then
    # silently poison every downstream comparison.
    if kind is float and not math.isfinite(value):
        return None, "must be a finite number"
    lo, hi = _CONFIG_BOUNDS.get(key, (0, None))
    if lo is not None and value < lo:
        return None, f"must be at least {lo}"
    if hi is not None and value > hi:
        return None, f"must be at most {hi}"
    return str(value), None


def _num_config(key: str, cast=int, minimum=None):
    """Read a numeric config value, never raising on a malformed stored value.

    Delegates to StateDB.get_config_int / get_config_float so this module and
    the engine cannot drift apart on coercion semantics, and applies the same
    _CONFIG_BOUNDS used to validate the value on input.  Defensive on purpose:
    a pre-fix database can still hold a "" written by the old save_settings,
    and in _scheduler a raising int() killed the coroutine outright.
    """
    default = cast(DEFAULT_CONFIG[key])
    lo, hi = _CONFIG_BOUNDS.get(key, (minimum, None))
    if minimum is not None:
        lo = minimum if lo is None else max(lo, minimum)
    if state_db is None:
        return default
    if cast is float:
        return state_db.get_config_float(key, default, minimum=lo, maximum=hi)
    return state_db.get_config_int(key, default, minimum=lo, maximum=hi)


@app.post("/settings", response_class=HTMLResponse)
async def save_settings(request: Request):
    form = await request.form()
    errors = []
    for key in DEFAULT_CONFIG:
        if key in form:
            value, error = _validate_config_value(key, form[key])
            if error:
                # Keep the previously stored value rather than writing garbage or
                # silently resetting the field to its default mid-edit.
                errors.append(f"{key} {error}")
                continue
            state_db.set_config(key, value)
    # Handle checkbox (unchecked = absent from form)
    if "overwrite_existing" not in form:
        state_db.set_config("overwrite_existing", "false")
    if "quality_gate_enabled" not in form:
        state_db.set_config("quality_gate_enabled", "false")
    build_engine()
    if errors:
        return HTMLResponse(
            # Every other key in the submission was written above, so "Not
            # saved" would be a lie; name only the fields that were rejected.
            '<span class="text-err text-xs font-mono">Saved, except '
            f'{escape("; ".join(errors))} (kept previous value)</span>'
        )
    return HTMLResponse(
        '<span class="text-ok text-xs font-mono" style="animation:fadeUp 0.3s ease-out">Saved</span>'
    )


# --- Provider CRUD ---

DEFAULT_EXTRA_PARAMS = json.dumps(
    {
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
        "reasoning_effort": "off",
    },
    indent=2,
)

# 1x1 transparent PNG — enough for a "does this provider/key/params combo work" test call.
TEST_IMAGE_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
    "+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def _pretty_json(raw: str) -> str:
    """Pretty-print stored extra_params JSON; falls back to the raw string if it's malformed
    so a bad edit is never silently discarded — the user sees exactly what they typed."""
    try:
        return json.dumps(json.loads(raw), indent=2)
    except (TypeError, ValueError):
        return raw or "{}"


def _render_provider_card(p: dict, models_html: str = "", error: str = "") -> str:
    """Render a single provider card form."""
    pid = p.get("id", "new")
    is_new = pid == "new"
    checked = "checked" if p.get("enabled", 1) else ""
    enabled_dot = "dot-ok" if p.get("enabled", 1) else "dot-err"
    extra_params = DEFAULT_EXTRA_PARAMS if is_new else _pretty_json(p.get("extra_params") or "{}")
    last4 = p.get("api_key_last4")
    key_placeholder = (
        f"•••• saved (…{last4}) · leave blank to keep" if last4
        else "sk-... (optional, for hosted APIs)"
    )
    # Existing cards auto-save themselves in place; the "new" card (client-side only,
    # see addProviderCard() in index.html) still targets the full list on its one-time Save.
    target = "#provider-list" if is_new else f"#provider-{pid}"
    swap = "innerHTML" if is_new else "outerHTML"
    error_html = f'<p class="text-err text-xs font-mono">{escape(error)}</p>' if error else ""
    return f"""
    <div class="glass p-5 provider-card" id="provider-{pid}">
      <form hx-post="/providers" hx-target="{target}" hx-swap="{swap}"
            {'hx-trigger="change delay:500ms"' if not is_new else ''} class="space-y-4">
        <input type="hidden" name="id" value="{pid if not is_new else ''}">
        <div class="flex items-center justify-between">
          <div class="flex items-center gap-2">
            <span class="dot {enabled_dot}"></span>
            <span class="font-display text-sm font-semibold text-txt">Provider #{pid}</span>
          </div>
          <div class="flex items-center gap-4">
            <label class="flex items-center gap-2 text-xs text-txt-3 cursor-pointer">
              <input type="checkbox" name="enabled" value="1" {checked}> Enabled
            </label>
            {f'<button type="button" hx-delete="/providers/{pid}" hx-target="#provider-list" hx-swap="innerHTML" hx-confirm="Delete this provider?" class="text-err hover:text-err text-xs opacity-60 hover:opacity-100 transition-opacity">Delete</button>' if not is_new else ''}
          </div>
        </div>

        {error_html}

        <div class="flex gap-2">
          <input name="url" value="{escape(p.get('url', ''))}" placeholder="http://your-llm-server:1234/v1"
                 class="input-field flex-1">
          <button type="button" hx-post="/providers/validate" hx-include="closest form"
                  hx-target="#models-{pid}" hx-swap="innerHTML"
                  class="btn btn-ghost btn-sm whitespace-nowrap">Validate</button>
        </div>

        <div>
          <label class="block text-xs text-txt-3 mb-1.5">Model</label>
          <div id="models-{pid}" class="flex gap-2">
            {models_html or f'<input name="model" value="{escape(p.get("model", ""))}" placeholder="model name" class="input-field flex-1">'}
          </div>
        </div>

        <div>
          <label class="block text-xs text-txt-3 mb-1.5">API Key</label>
          <div class="flex gap-2 items-center">
            <input type="password" name="api_key" value="" placeholder="{escape(key_placeholder)}"
                   autocomplete="off" class="input-field flex-1 font-mono">
            <label class="flex items-center gap-1.5 text-xs text-txt-3 cursor-pointer whitespace-nowrap">
              <input type="checkbox" name="clear_api_key" value="1"> Remove key
            </label>
          </div>
        </div>

        <details class="text-xs">
          <summary class="text-txt-3 cursor-pointer hover:text-txt-2 text-xs">Parameters</summary>
          <div class="grid grid-cols-4 gap-3 mt-3">
            <div><label class="block text-txt-3 mb-1 text-xs">Concurrency</label>
              <input name="concurrency" type="number" value="{p.get('concurrency', 4)}" class="input-field text-xs"></div>
            <div><label class="block text-txt-3 mb-1 text-xs">Timeout (s)</label>
              <input name="timeout" type="number" value="{p.get('timeout', 120)}" class="input-field text-xs"></div>
            <div><label class="block text-txt-3 mb-1 text-xs">Max Tokens</label>
              <input name="max_tokens" type="number" value="{p.get('max_tokens', 500)}" class="input-field text-xs"></div>
            <div><label class="block text-txt-3 mb-1 text-xs">Temperature</label>
              <input name="temperature" type="number" step="0.05" value="{p.get('temperature', 0.7)}" class="input-field text-xs"></div>
          </div>
          <div class="mt-3">
            <label class="block text-txt-3 mb-1 text-xs">Extra request body params (JSON, merged into every request)</label>
            <textarea name="extra_params" rows="6" spellcheck="false"
                      class="input-field text-xs font-mono w-full">{escape(extra_params)}</textarea>
          </div>
        </details>

        <div id="test-result-{pid}" class="text-xs"></div>

        <div class="flex gap-2 items-center">
          <button type="button" hx-post="/providers/test" hx-include="closest form"
                  hx-target="#test-result-{pid}" hx-swap="innerHTML"
                  class="btn btn-ghost btn-sm">Test</button>
          {'' if not is_new else '<button type="submit" class="btn btn-warm btn-sm">Save</button>'}
        </div>
      </form>
    </div>"""


@app.get("/providers", response_class=HTMLResponse)
async def list_providers():
    providers = state_db.get_providers()
    if not providers:
        return HTMLResponse(
            '<p class="text-txt-3 text-xs py-2">No providers configured. Add one below.</p>'
        )
    cards = "".join(_render_provider_card(p) for p in providers)
    return HTMLResponse(cards)


def _resolve_test_api_key(form) -> Optional[str]:
    """Typed key wins; otherwise fall back to the stored (decrypted) key for an
    existing provider, so Validate/Test work without retyping an already-saved key."""
    api_key = (form.get("api_key") or "").strip()
    if api_key:
        return api_key
    pid = (form.get("id") or "").strip()
    if not pid:
        return None
    stored = state_db.get_provider(int(pid), include_secrets=True)
    return stored.get("api_key") if stored else None


@app.post("/providers/validate", response_class=HTMLResponse)
async def validate_provider(request: Request):
    form = await request.form()
    url = (form.get("url") or "").strip().rstrip("/")
    current_model = (form.get("model") or "").strip()
    if not url:
        return HTMLResponse('<span class="text-err text-xs">No URL</span>')

    try:
        api_key = _resolve_test_api_key(form)
    except Exception:
        return HTMLResponse('<span class="text-err text-xs">Could not read stored key</span>')

    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{url}/models", headers=headers)
            if resp.status_code == 200:
                models = resp.json().get("data", [])
                names = [m.get("id", "?") for m in models]
                if not names:
                    return HTMLResponse('<span class="text-warn text-xs">No models found</span>')
                options = "".join(
                    f'<option value="{escape(n)}" {"selected" if n == current_model else ""}>{escape(n)}</option>'
                    for n in names
                )
                return HTMLResponse(
                    f'<select name="model" class="input-field flex-1">'
                    f'{options}</select>'
                    f'<span class="text-ok text-xs whitespace-nowrap font-mono">{len(names)} models</span>'
                )
            return HTMLResponse(f'<span class="text-warn text-xs">Status {resp.status_code}</span>')
    except Exception as e:
        return HTMLResponse(f'<span class="text-err text-xs">{escape(str(e))}</span>')


@app.post("/providers/test", response_class=HTMLResponse)
async def test_provider(request: Request):
    """Fires one real chat-completion request with the form's current url/model/key/
    extra_params so a hosted provider's rejection (bad param, bad key, ...) shows up
    verbatim before the provider is trusted with a full batch run."""
    form = await request.form()
    url = (form.get("url") or "").strip().rstrip("/")
    model = (form.get("model") or "").strip()
    if not url or not model:
        return HTMLResponse('<span class="text-err text-xs">URL and model required to test</span>')

    extra_params_raw = (form.get("extra_params") or "{}").strip()
    try:
        json.loads(extra_params_raw or "{}")
    except json.JSONDecodeError as e:
        return HTMLResponse(f'<span class="text-err text-xs font-mono">Invalid extra params JSON: {escape(str(e))}</span>')

    try:
        api_key = _resolve_test_api_key(form)
    except Exception:
        return HTMLResponse('<span class="text-err text-xs">Could not read stored key — re-enter it to test</span>')

    provider = {
        "id": (form.get("id") or "").strip() or "test",
        "url": url,
        "model": model,
        "api_key": api_key,
        "max_tokens": 10,
        "temperature": float(form.get("temperature", 0.7)),
        "extra_params": extra_params_raw,
    }
    body = build_chat_body(provider, "Reply with just OK.", TEST_IMAGE_B64)

    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(f"{url}/chat/completions", json=body, headers=auth_headers(provider))
        if resp.status_code >= 400:
            return HTMLResponse(
                f'<span class="text-err text-xs font-mono">HTTP {resp.status_code}: {escape(resp.text[:500])}</span>'
            )
        data = resp.json()
        reply = data.get("choices", [{}])[0].get("message", {}).get("content", "").strip()
        return HTMLResponse(f'<span class="text-ok text-xs">OK — provider responded: {escape(reply[:200])}</span>')
    except httpx.TimeoutException:
        return HTMLResponse('<span class="text-err text-xs">Timed out</span>')
    except Exception as e:
        return HTMLResponse(f'<span class="text-err text-xs">{escape(str(e))}</span>')


@app.post("/providers", response_class=HTMLResponse)
async def save_provider(request: Request):
    form = await request.form()

    extra_params_raw = (form.get("extra_params") or "{}").strip()
    try:
        json.loads(extra_params_raw or "{}")
    except json.JSONDecodeError as e:
        return await _provider_save_error(form, f"Invalid extra params JSON: {e}")

    data = {
        "url": (form.get("url") or "").strip().rstrip("/"),
        "model": (form.get("model") or "").strip(),
        "concurrency": int(form.get("concurrency", 4)),
        "timeout": int(form.get("timeout", 120)),
        "max_tokens": int(form.get("max_tokens", 500)),
        "temperature": float(form.get("temperature", 0.7)),
        "enabled": 1 if form.get("enabled") else 0,
        "extra_params": extra_params_raw,
    }
    api_key = (form.get("api_key") or "").strip()
    if api_key:
        data["api_key"] = api_key
    elif form.get("clear_api_key"):
        data["clear_api_key"] = True

    if not data["url"] or not data["model"]:
        return await _provider_save_error(form, "URL and model required")

    pid = (form.get("id") or "").strip()
    if pid:
        state_db.update_provider(int(pid), data)
        build_engine()
        updated = state_db.get_provider(int(pid))
        return HTMLResponse(_render_provider_card(updated))
    else:
        state_db.add_provider(data)
        build_engine()
        return await list_providers()


async def _provider_save_error(form, message: str) -> HTMLResponse:
    """On validation failure, re-render the card (not just an error span) so an
    existing provider's outerHTML auto-save target doesn't get replaced with a
    dead-end error — the form has to survive so the user can fix and resubmit."""
    pid = (form.get("id") or "").strip()
    if not pid:
        return HTMLResponse(f'<span class="text-err text-xs font-mono">{escape(message)}</span>')
    display = state_db.get_provider(int(pid)) or {"id": int(pid)}
    display.update({
        "url": form.get("url", display.get("url", "")),
        "model": form.get("model", display.get("model", "")),
        "concurrency": form.get("concurrency", display.get("concurrency")),
        "timeout": form.get("timeout", display.get("timeout")),
        "max_tokens": form.get("max_tokens", display.get("max_tokens")),
        "temperature": form.get("temperature", display.get("temperature")),
        "enabled": 1 if form.get("enabled") else 0,
        "extra_params": form.get("extra_params", display.get("extra_params")),
    })
    return HTMLResponse(_render_provider_card(display, error=message))


@app.delete("/providers/{provider_id}", response_class=HTMLResponse)
async def delete_provider(provider_id: int):
    state_db.delete_provider(provider_id)
    build_engine()
    return await list_providers()


# --- Endpoints health ---


@app.get("/endpoints", response_class=HTMLResponse)
async def endpoints_status():
    active = _get_active_engine()
    if not active or not active.llm.providers:
        return HTMLResponse("<p class='text-txt-3 text-xs'>No providers configured</p>")
    health = await active.llm.health_check()
    rows = ""
    for pid, info in health.items():
        dot = "dot-ok" if info["online"] else "dot-err"
        rows += (
            f'<tr>'
            f'<td class="font-mono text-txt-3 text-xs">#{pid}</td>'
            f'<td class="font-mono text-txt-2 text-xs">{escape(info["url"])}</td>'
            f'<td class="font-mono text-xs text-txt-3">{escape(info["model"])}</td>'
            f'<td><span class="dot {dot}"></span></td>'
            f'</tr>'
        )
    return HTMLResponse(
        f'<table class="data-table"><thead><tr>'
        f'<th>ID</th><th>URL</th><th>Model</th><th>Status</th>'
        f'</tr></thead><tbody>{rows}</tbody></table>'
    )


# --- Run controls ---


def _task_done_callback(task: asyncio.Task):
    """Log unhandled exceptions from background batch tasks."""
    try:
        exc = task.exception()
        if exc:
            logger.error(f"Batch task failed: {exc}")
            if engine:
                engine.progress.message = f"Error: {exc}"
    except asyncio.CancelledError:
        pass


def _audit_done_callback(task: asyncio.Task):
    """Log unhandled exceptions from the background audit task — /audit/status only
    surfaces them if someone happens to be polling it."""
    try:
        exc = task.exception()
        if exc:
            logger.error(f"Audit task failed: {exc}")
    except asyncio.CancelledError:
        pass


def _get_schedule_info():
    mode = state_db.get_config("schedule_mode", "daily") if state_db else "daily"
    stime = state_db.get_config("schedule_time", "03:00") if state_db else "03:00"
    hours = _num_config("watch_interval_hours", int, minimum=1)
    last_ts = state_db.get_last_run_timestamp() if state_db else None
    return compute_schedule(
        now=datetime.now(),
        last_run_raw=last_ts,
        mode=mode,
        schedule_time=stime,
        interval_hours=hours,
    )


async def _scheduler():
    """Overdue-aware background scheduler.

    Checks every 60s whether a scheduled run is due (daily fixed time or interval).
    On boot, waits a 60s grace period before triggering any overdue catch-up run.
    """
    await asyncio.sleep(60)
    while True:
        try:
            info = _get_schedule_info()
            if info.is_overdue:
                if (_task and not _task.done()) or (_audit_task and not _audit_task.done()):
                    logger.debug("Scheduler: due, but batch or audit already running")
                else:
                    logger.info(
                        f"Scheduler: starting scheduled batch (mode={info.mode}, "
                        f"last_run={info.last_run.isoformat() if info.last_run else 'never'})"
                    )
                    build_engine()
                    _task_ref = asyncio.create_task(engine.run_batch(resume=True))
                    _task_ref.add_done_callback(_task_done_callback)
                    globals()["_task"] = _task_ref
                    globals()["_running_engine"] = engine
                    if cleaner and state_db.get_config("cleaner_enabled", "true").lower() == "true":
                        if not (_cleaner_task and not _cleaner_task.done()):
                            globals()["_cleaner_task"] = asyncio.create_task(cleaner.run_scan())
                    # Wait a bit so last_run_timestamp advances before next check
                    await asyncio.sleep(120)
                    continue
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"Scheduler iteration failed: {e}", exc_info=True)
            await asyncio.sleep(60)

@app.post("/run/start")
async def start_run(request: Request):
    global _task, _running_engine
    if _task and not _task.done():
        return JSONResponse({"error": "Already running"}, status_code=409)
    fresh = request.query_params.get("fresh") == "true"
    build_engine()
    if fresh:
        state_db.clear_all()
        state_db.conn.execute("DELETE FROM metadata WHERE key = 'last_run_timestamp'")
        state_db.conn.commit()
        logger.info("Fresh start: cleared all processed assets and last_run_timestamp")
    _running_engine = engine
    _task = asyncio.create_task(engine.run_batch(resume=True))
    _task.add_done_callback(_task_done_callback)
    return JSONResponse({"status": "started"})


@app.post("/run/stop")
async def stop_run():
    active = _get_active_engine()
    if active:
        active.stop()
    return JSONResponse({"status": "stopping"})


@app.get("/run/status", response_class=HTMLResponse)
async def run_status():
    active = _get_active_engine()
    if not active:
        return HTMLResponse("<p>Not initialized</p>")
    p = active.progress

    total = p.total or 1
    completed = p.done + p.failed + p.skipped
    pct = min(100, int((completed / total) * 100))

    if p.running:
        bar_class = "progress-active"
        html = f"""
    <div class="space-y-4">
        <div class="flex items-center gap-3">
            <button onclick="fetch('/run/stop',{{method:'POST'}})" class="btn btn-danger btn-sm">Stop</button>
            <div class="dot dot-warn dot-pulse"></div>
            <span class="text-txt-2 text-sm">Processing...</span>
        </div>
        <div class="flex justify-between text-sm">
            <span class="text-txt-2">{escape(p.message)}</span>
            <span class="font-mono text-warm text-xs">{completed}/{p.total}</span>
        </div>
        <div class="w-full bg-base-deep rounded-full h-2 overflow-hidden">
            <div class="{bar_class} rounded-full h-2 transition-all duration-500"
                 style="width:{pct}%"></div>
        </div>
        <div class="flex gap-6 text-xs font-mono">
            <span class="text-ok">{p.done} done</span>
            <span class="text-err">{p.failed} failed</span>
            <span class="text-warn">{p.skipped} skip</span>
            <span class="text-txt-3">{p.rate:.1f}/min</span>
        </div>"""

        # Per-provider breakdown
        provider_rows = ""
        for pid, ps in p.provider_stats.items():
            model = escape(ps.get("model", "?"))
            status = ps.get("status", "active")
            status_dot = {
                "active": "dot-ok",
                "backoff": "dot-warn dot-pulse",
                "exhausted": "dot-err dot-pulse",
                "disabled": "dot-err",
            }.get(status, "dot-warn")
            provider_rows += (
                f'<div class="flex justify-between items-center text-xs">'
                f'<span class="text-txt-3 font-mono">'
                f'<span class="dot {status_dot}" style="margin-right:6px"></span>'
                f'#{pid} '
                f'<span class="text-txt-2">{model}</span></span>'
                f'<span class="font-mono">'
                f'<span class="text-ok">{ps["done"]}</span> / '
                f'<span class="text-err">{ps["failed"]}</span>'
                f' &middot; <span class="text-txt-3">{ps["rate"]:.1f}/min</span>'
                f'</span></div>'
            )
        if provider_rows:
            html += f"""
        <div class="mt-3 pt-3 border-t border-edge space-y-1.5">
            <div class="text-txt-3 text-xs font-mono uppercase tracking-widest mb-1">Per Provider</div>
            {provider_rows}
        </div>"""

        html += "\n    </div>"
    else:
        html = f"""
    <div class="space-y-4">
        <div class="flex items-center gap-3 flex-wrap">
            <button onclick="fetch('/run/start',{{method:'POST'}})" class="btn btn-warm btn-sm">Start Processing</button>
            <button onclick="fetch('/run/reset-failed',{{method:'POST'}})" class="btn btn-ghost btn-sm">Reset Failed</button>
            <button onclick="if(confirm('WARNING: This will DELETE all {state_db.get_stats().get('done',0)} tracked records from the database and re-generate descriptions for ALL photos from scratch.\\n\\nExisting descriptions in Immich will be OVERWRITTEN.\\n\\nThis action cannot be undone. Continue?'))fetch('/run/start?fresh=true',{{method:'POST'}})"
                class="btn btn-ghost btn-sm text-err">Start Fresh</button>
        </div>
        <div class="mt-2 space-y-1 text-txt-3" style="font-size:11px">
            <p><span class="text-warm">Start Processing</span> — scans your library, skips already-described photos, processes the rest</p>
            <p><span class="text-txt-2">Reset Failed</span> — clears failed records so they get retried on next run</p>
            <p><span class="text-err">Start Fresh</span> — wipes all tracking and re-processes every photo from scratch</p>
        </div>
    </div>"""
    return HTMLResponse(html)


# --- Assets ---


@app.get("/assets", response_class=HTMLResponse)
async def list_assets(status: str = None, limit: int = 50):
    recent = state_db.get_recent(limit, status if status != "all" else None)
    if not recent:
        return HTMLResponse('<p class="text-txt-3 text-xs py-4">No assets processed yet</p>')

    rows = ""
    for a in recent:
        dot = {"done": "dot-ok", "failed": "dot-err"}.get(a["status"], "dot-warn")
        preview = escape((a.get("description_preview") or a.get("error") or "")[:100])
        dur = f'{a.get("duration_ms", 0)}ms' if a.get("duration_ms") else "-"
        score = a.get("quality_score")
        score_html = f'{score:.2f}' if score is not None else "-"
        score_class = "text-err" if score is not None and score > _num_config("repetition_threshold", float) else "text-txt-3"
        ts = (a.get("processed_at") or "")[:16]
        model = escape(a.get("model_used") or "-")
        aid = a["asset_id"]

        retry = ""
        if a["status"] == "failed":
            retry = (
                f'<button hx-post="/assets/{aid}/retry" '
                f'hx-target="closest tr" hx-swap="outerHTML" '
                f'class="text-warm hover:text-warm text-xs opacity-60 hover:opacity-100 transition-opacity"'
                f' onclick="event.stopPropagation()">retry</button>'
            )

        rows += f"""<tr class="cursor-pointer"
                        hx-get="/assets/{aid}" hx-target="next .asset-detail" hx-swap="innerHTML"
                        onclick="this.nextElementSibling.classList.toggle('hidden')">
            <td><span class="dot {dot}"></span></td>
            <td class="font-mono text-txt-2 text-xs">{aid[:12]}...</td>
            <td class="text-xs max-w-md truncate text-txt-2">{preview}</td>
            <td class="font-mono text-xs text-txt-3">{model}</td>
            <td class="font-mono text-xs text-txt-3">{dur}</td>
            <td class="font-mono text-xs {score_class}">{score_html}</td>
            <td class="font-mono text-xs text-txt-3">{ts}</td>
            <td>{retry}</td>
        </tr>
        <tr class="asset-detail hidden"><td colspan="8" class="p-0">
            <div class="px-4 py-2 text-txt-3 text-xs">Loading...</div>
        </td></tr>"""

    return HTMLResponse(f"""<table class="data-table">
        <thead><tr>
            <th>Status</th><th>Asset</th><th>Preview</th><th>Model</th><th>Time</th><th>Score</th><th>Date</th><th></th>
        </tr></thead>
        <tbody>{rows}</tbody>
    </table>""")


@app.get("/assets/{asset_id}", response_class=HTMLResponse)
async def asset_detail(asset_id: str):
    """Returns detail HTML for an asset: thumbnail, prompt, description, provider info."""
    row = state_db.get_asset(asset_id)

    if not row:
        return HTMLResponse('<td colspan="8" class="p-4 text-txt-3 text-xs">Not found</td>')

    # Fetch full description from Immich (DB preview is truncated to 200 chars)
    full_desc = row.get("description_preview") or ""
    if immich and row.get("status") in ("done", "failed"):
        try:
            detail = await immich.get_asset(asset_id)
            full_desc = detail.get("exifInfo", {}).get("description") or full_desc
        except Exception:
            pass
    preview = escape(full_desc)
    prompt = escape(row.get("prompt_used") or "N/A")
    model = escape(row.get("model_used") or "-")
    endpoint = escape(row.get("endpoint_used") or "-")
    pid = row.get("provider_id") or "-"
    dur = f'{row.get("duration_ms", 0)}ms' if row.get("duration_ms") else "-"
    score = row.get("quality_score")
    score_str = f'{score:.2f}' if score is not None else "N/A"
    error = escape(row.get("error") or "")

    immich_link = f"https://photos.maheidem.com/photos/{asset_id}"

    return HTMLResponse(f"""<td colspan="8" style="padding:0">
    <div style="background:#161925;border:1px solid #2a2d3a;border-radius:10px;padding:16px;margin:4px 8px">
        <div style="display:flex;gap:16px">
            <img src="/assets/{asset_id}/thumbnail" alt=""
                 style="width:120px;height:120px;object-fit:cover;border-radius:8px;border:1px solid #2a2d3a;flex-shrink:0"
                 onerror="this.style.display='none'">
            <div style="flex:1;min-width:0;font-size:13px">
                <div style="margin-bottom:8px">
                    <a href="{immich_link}" target="_blank" style="color:#d4915c;font-family:monospace;font-size:12px;margin-right:16px">Open in Immich</a>
                    <span style="color:#888;font-family:monospace;font-size:11px;margin-right:12px">Provider #{pid}</span>
                    <span style="color:#888;font-family:monospace;font-size:11px;margin-right:12px">{model}</span>
                    <span style="color:#888;font-family:monospace;font-size:11px">{dur}</span>
                    <span style="color:#888;font-family:monospace;font-size:11px">Score: {score_str}</span>
                </div>
                {f'<div style="color:#f87171;font-size:12px;margin-bottom:6px">Error: {error}</div>' if error else ''}
                <div style="color:#777;font-size:10px;font-family:monospace;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:4px">Description</div>
                <p style="color:#c8c6c3;line-height:1.6;margin:0 0 10px 0">{preview}</p>
                <details>
                    <summary style="color:#777;cursor:pointer;font-size:11px;font-family:monospace">Full Prompt</summary>
                    <pre style="background:#0f1119;border:1px solid #2a2d3a;padding:12px;border-radius:8px;margin-top:6px;
                                white-space:pre-wrap;line-height:1.5;color:#b0aead;font-family:monospace;font-size:11px;
                                max-height:200px;overflow-y:auto">{prompt}</pre>
                </details>
            </div>
        </div>
    </div>
    </td>""")


@app.get("/assets/{asset_id}/thumbnail")
async def asset_thumbnail(asset_id: str):
    """Proxy Immich thumbnail (supports multi-account cleaner items)."""
    if not immich:
        return Response(status_code=503)
    thumb = await immich.get_thumbnail(asset_id)
    if not thumb and cleaner:
        thumb = await cleaner.get_thumbnail_for_asset(asset_id)
    if not thumb:
        return Response(status_code=404)
    return Response(content=thumb, media_type="image/jpeg")


@app.post("/assets/{asset_id}/retry", response_class=HTMLResponse)
async def retry_asset(asset_id: str):
    state_db.conn.execute(
        "DELETE FROM processed WHERE asset_id = ?", (asset_id,)
    )
    state_db.conn.commit()
    return HTMLResponse(
        '<tr><td colspan="8" class="text-ok text-xs font-mono py-2 px-3">'
        "Queued for retry on next run</td></tr>"
    )


@app.get("/preview", response_class=HTMLResponse)
async def preview_playground():
    """Preview playground: 5 random asset cards with context and Generate buttons."""
    if not immich:
        return HTMLResponse("<p class='text-err text-xs'>Not connected to Immich</p>")
    try:
        resp = await immich.client.post(
            f"{immich.api_url}/search/metadata",
            json={"type": "IMAGE", "size": 100, "page": 1, "withExif": True},
        )
        resp.raise_for_status()
        items = resp.json().get("assets", {}).get("items", [])
        if not items:
            return HTMLResponse("<p class='text-txt-3 text-xs'>No assets found</p>")

        samples = random.sample(items, min(5, len(items)))
        providers = state_db.get_providers(enabled_only=True)
        # Playground deliberately uses the freshly-built global engine, NOT
        # _get_active_engine(): it exists to test the CURRENT settings, and the
        # running batch's pool holds pre-edit provider/prompt config.
        cards = ""

        for asset in samples:
            aid = asset["id"]
            detail = await immich.get_asset(aid)
            exif = detail.get("exifInfo") or {}

            people = [p["name"] for p in detail.get("people", []) if p.get("name")]
            ocr_min = _num_config("ocr_min_score", float)
            # get_ocr_text does blocking psycopg I/O (up to connect_timeout on a
            # reconnect) — never run it on the event loop.
            ocr = await asyncio.to_thread(immich.get_ocr_text, aid, ocr_min)
            nearby = await immich.get_nearby_count(detail)

            prompt = engine.prompt.build(
                detail, ocr_text=ocr, nearby_count=nearby, people=people,
            )

            fname = escape(detail.get("originalFileName", "unknown"))
            cam_parts = [p for p in [exif.get("make"), exif.get("model")] if p]
            cam = escape(" ".join(cam_parts)) if cam_parts else ""
            dt_str = (exif.get("dateTimeOriginal") or "")[:16]
            city = exif.get("city") or ""
            state_name = exif.get("state") or ""
            loc_parts = [p for p in [city, state_name] if p]
            loc = escape(", ".join(loc_parts))

            people_html = ""
            if people:
                names = escape(", ".join(people[:6]))
                extra = f" +{len(people) - 6}" if len(people) > 6 else ""
                people_html = f'<div style="font-size:12px;color:#8b8990;margin-top:2px">People: {names}{extra}</div>'

            ocr_html = ""
            if ocr:
                ocr_preview = escape(ocr[:80]) + ("..." if len(ocr) > 80 else "")
                ocr_html = f'<div style="font-size:11px;color:#5a5862;margin-top:2px;font-style:italic">OCR: "{ocr_preview}"</div>'

            # Build per-provider Generate buttons
            provider_buttons = ""
            for prov in providers:
                pid = prov["id"]
                pmodel = escape(prov.get("model", "?"))
                short_model = escape(pmodel.split("/")[-1][:20])
                provider_buttons += (
                    f'<button hx-post="/preview/generate/{aid}?provider_id={pid}" '
                    f'hx-target="#preview-resp-{aid[:8]}-{pid}" '
                    f'hx-swap="innerHTML" '
                    f'class="btn btn-ghost btn-sm" style="font-size:11px">'
                    f'#{pid} {short_model}</button>'
                )
            # "All" button to fire all providers at once
            all_pids = ",".join(str(prov["id"]) for prov in providers)
            provider_buttons += (
                f'<button onclick="this.parentElement.querySelectorAll(\'[hx-post]\')'
                f'.forEach(b=>htmx.trigger(b,\'click\'))" '
                f'class="btn btn-warm btn-sm" style="font-size:11px">All</button>'
            )

            # Build response slots for each provider
            response_slots = ""
            for prov in providers:
                pid = prov["id"]
                response_slots += f'<div id="preview-resp-{aid[:8]}-{pid}"></div>'

            cards += f"""
            <div class="glass p-4 fade-up" style="margin-bottom:12px">
              <div style="display:flex;gap:14px">
                <img src="/assets/{aid}/thumbnail" alt=""
                     style="width:100px;height:100px;object-fit:cover;border-radius:8px;border:1px solid #252836;flex-shrink:0"
                     onerror="this.style.display='none'">
                <div style="flex:1;min-width:0">
                  <div style="font-size:13px;color:#e8e6e3;font-weight:500">{fname}</div>
                  <div style="font-size:11px;color:#5a5862;margin-top:2px;font-family:'JetBrains Mono',monospace">
                    {f'{cam} &middot; ' if cam else ''}{dt_str}{f' &middot; {loc}' if loc else ''}
                  </div>
                  {people_html}
                  {ocr_html}
                  <details style="margin-top:8px">
                    <summary style="color:#5a5862;cursor:pointer;font-size:11px;font-family:'JetBrains Mono',monospace">Prompt</summary>
                    <pre style="background:#0f1119;border:1px solid #252836;padding:10px;border-radius:8px;margin-top:6px;
                                white-space:pre-wrap;line-height:1.5;color:#b0aead;font-family:'JetBrains Mono',monospace;font-size:11px;
                                max-height:160px;overflow-y:auto">{escape(prompt)}</pre>
                  </details>
                  <div style="margin-top:8px;display:flex;gap:6px;flex-wrap:wrap">
                    {provider_buttons}
                  </div>
                  <div style="margin-top:8px">{response_slots}</div>
                </div>
              </div>
            </div>"""

        return HTMLResponse(cards)
    except Exception as e:
        return HTMLResponse(f"<p class='text-err text-xs'>Error: {escape(str(e))}</p>")


@app.post("/preview/generate/{asset_id}", response_class=HTMLResponse)
async def preview_generate(asset_id: str, request: Request):
    """Run full LLM pipeline on one asset WITHOUT saving to Immich."""
    # Must be the global engine, not _get_active_engine(). Two reasons: the
    # playground tests CURRENT settings (the running pool has pre-edit config),
    # and LLMPool.generate/generate_with add failing providers to _disabled —
    # against a running batch a playground experiment could disable a provider
    # mid-run.
    if not immich or not engine:
        return HTMLResponse('<span class="text-err text-xs">Not initialized</span>')

    pid_str = request.query_params.get("provider_id")
    target_provider_id = int(pid_str) if pid_str else None

    try:
        start = _time.monotonic()

        detail = await immich.get_asset(asset_id)
        people = [p["name"] for p in detail.get("people", []) if p.get("name")]
        ocr_min = _num_config("ocr_min_score", float)
        ocr = await asyncio.to_thread(immich.get_ocr_text, asset_id, ocr_min)
        window = _num_config("nearby_window_minutes", int)
        nearby = await immich.get_nearby_count(detail, window)

        prompt_text = engine.prompt.build(
            detail, ocr_text=ocr, nearby_count=nearby, people=people,
        )

        thumb = await immich.get_thumbnail(asset_id)
        if not thumb:
            return HTMLResponse('<span class="text-err text-xs">Thumbnail unavailable</span>')

        image_b64 = base64.b64encode(thumb).decode()

        if target_provider_id is not None:
            description, used_pid, model_used = await engine.llm.generate_with(
                target_provider_id, prompt_text, image_b64,
            )
        else:
            description, used_pid, model_used = await engine.llm.generate(
                prompt_text, image_b64,
            )

        from engine import compute_repetition_score
        quality_score = compute_repetition_score(description)
        threshold = _num_config("repetition_threshold", float)
        score_color = "#f87171" if quality_score > threshold else "#5a5862"

        duration = _time.monotonic() - start
        dur_str = f"{duration:.1f}s"
        model_str = escape(model_used or "?")

        return HTMLResponse(f"""
        <div style="background:#161925;border:1px solid #252836;border-radius:8px;padding:12px;margin-top:4px">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">
                <span style="color:#5a5862;font-size:10px;font-family:'JetBrains Mono',monospace;text-transform:uppercase;letter-spacing:0.08em">#{used_pid} {model_str}</span>
                <span style="color:{score_color};font-size:11px;font-family:'JetBrains Mono',monospace">score: {quality_score:.2f}</span>
                <span style="color:#5a5862;font-size:11px;font-family:'JetBrains Mono',monospace">{dur_str}</span>
            </div>
            <p style="color:#c8c6c3;font-size:13px;line-height:1.6;margin:0">{escape(description)}</p>
        </div>""")

    except Exception as e:
        return HTMLResponse(f'<span class="text-err text-xs">Error: {escape(str(e))}</span>')


@app.post("/run/reset-failed")
async def reset_failed():
    state_db.reset_failed()
    return JSONResponse({"status": "ok"})


_audit_task: asyncio.Task = None
_running_audit_engine: ProcessingEngine = None


@app.post("/audit/start")
async def start_audit():
    global _audit_task, _running_audit_engine
    if _audit_task and not _audit_task.done():
        return JSONResponse({"error": "Audit already running"}, status_code=409)
    if _task and not _task.done():
        return JSONResponse({"error": "Batch running — wait for it to finish"}, status_code=409)
    build_engine()
    _running_audit_engine = engine
    _audit_task = asyncio.create_task(engine.run_audit())
    _audit_task.add_done_callback(_audit_done_callback)
    return JSONResponse({"status": "started"})


@app.get("/audit/status", response_class=HTMLResponse)
async def audit_status():
    if _audit_task and not _audit_task.done():
        active = _running_audit_engine or engine
        msg = active.progress.message if active else "Running..."
        return HTMLResponse(
            f'<div class="flex items-center gap-2">'
            f'<div class="dot dot-warn dot-pulse"></div>'
            f'<span class="text-txt-2 text-xs">{escape(msg)}</span>'
            f'</div>'
        )
    if _audit_task and _audit_task.done():
        try:
            result = _audit_task.result()
            return HTMLResponse(
                f'<span class="text-ok text-xs font-mono">'
                f'Audit done: {result["scored"]} scored, {result["flagged"]} flagged</span>'
            )
        except Exception as e:
            return HTMLResponse(
                f'<span class="text-err text-xs">Error: {escape(str(e))}</span>'
            )
    return HTMLResponse("")



# --- Immich ML Gateway & AI Hub UI Routes ---

_health_cache: dict = {"ts": 0.0, "data": None}


async def _check_backends_health() -> dict:
    """Probe Immich, oMLX, and upstream Local ML (cached 15s)."""
    now = _time.monotonic()
    if _health_cache["data"] is not None and (now - _health_cache["ts"]) < 15.0:
        return _health_cache["data"]

    cfg = ml_gateway.resolve_settings()
    out = {"immich": False, "omlx": False, "local_ml": False}
    async with httpx.AsyncClient(timeout=3.0) as c:
        try:
            r = await c.get(f"{immich.api_url}/server/ping")
            out["immich"] = r.status_code == 200
        except Exception:
            pass
        try:
            headers = {"Authorization": f"Bearer {cfg.embed_api_key}"} if cfg.embed_api_key else {}
            r = await c.get(f"{cfg.embed_url}/models", headers=headers)
            out["omlx"] = r.status_code == 200
        except Exception:
            pass
        try:
            r = await c.get(f"{cfg.upstream_url}/ping")
            out["local_ml"] = r.status_code == 200
        except Exception:
            pass

    _health_cache["ts"] = now
    _health_cache["data"] = out
    return out


def _pick_random_ocr_asset_ids(limit: int = 8) -> list[str]:
    """Pick random active IMAGE asset IDs with OCR text (autocommit read-only)."""
    try:
        conn = immich._get_db()
        if conn is None:
            return []
        rows = conn.execute(
            'SELECT o."assetId" FROM asset_ocr o '
            'JOIN asset a ON a.id = o."assetId" '
            'WHERE a."deletedAt" IS NULL AND a.type = %s AND length(trim(o.text)) > 15 '
            'ORDER BY random() LIMIT %s',
            ("IMAGE", limit),
        ).fetchall()
        return [str(r[0]) for r in rows]
    except Exception:
        return []


@app.get("/ping", response_class=PlainTextResponse)
async def ml_ping():
    return PlainTextResponse("pong")


@app.post("/predict")
async def ml_predict(
    entries: str = Form(...),
    image: Optional[UploadFile] = File(default=None),
    text: Optional[str] = Form(default=None),
):
    image_bytes = await image.read() if image is not None else None
    result = await ml_gateway.predict(entries_raw=entries, image_bytes=image_bytes, text=text)
    return JSONResponse(result)


@app.get("/ml-gateway/stats")
async def ml_gateway_stats():
    return JSONResponse(ml_gateway.get_stats())


@app.get("/hub/overview", response_class=HTMLResponse)
async def hub_overview():
    """Unified Overview partial (auto-refreshes every 5s): health + 3 pillars + schedule."""
    health = await _check_backends_health()
    ml = ml_gateway.get_stats()
    tasks = ml["tasks"]
    db_stats = state_db.get_stats() if state_db else {}
    sched = _get_schedule_info()

    def _pill(name: str, ok: bool, detail: str = "") -> str:
        dot = "dot-ok" if ok else "dot-err"
        cls = "text-ok" if ok else "text-err"
        lbl = "Online" if ok else "Offline"
        extra = f' <span class="text-txt-3">· {escape(detail)}</span>' if detail else ""
        return (
            f'<div class="flex items-center gap-2 text-xs">'
            f'<span class="dot {dot}"></span>'
            f'<span class="text-txt-2 font-medium">{escape(name)}</span>'
            f'<span class="font-mono {cls}">{lbl}</span>{extra}</div>'
        )

    cv = tasks["clip_visual"]
    ct = tasks["clip_textual"]
    ocr = tasks["ocr"]
    ocr_skip = tasks["ocr_gate_skipped"]
    ocr_vlm = tasks["ocr_vlm"]
    faces = tasks["facial_recognition"]

    cv_ms = f'{cv["avg_ms"]} ms' if cv["avg_ms"] is not None else "—"
    ct_ms = f'{ct["avg_ms"]} ms' if ct["avg_ms"] is not None else "—"
    vlm_ms = f'{ocr_vlm["avg_ms"]} ms' if ocr_vlm["avg_ms"] is not None else "—"
    skip_pct = f'{round(100 * ocr_skip["count"] / ocr["count"])}%' if ocr["count"] > 0 else "—"

    clip_mode_lbl = f'oMLX · {ml["embed_model"]}' if ml["clip_mode"] == "omlx" else "Local Immich ML"
    ocr_mode_lbl = f'Gated VLM · {ml["ocr_vlm_model"]}' if ml["ocr_mode"] == "vlm_gated" else "Local PP-OCRv5"

    is_running = bool(_task and not _task.done())
    active_eng = _get_active_engine()
    if is_running and active_eng:
        p = active_eng.progress
        completed = p.done + p.failed + p.skipped
        pct = round(100 * completed / p.total, 1) if p.total else 0
        run_status_html = (
            f'<div class="mt-3 space-y-1.5">'
            f'<div class="flex justify-between text-xs font-mono text-warm">'
            f'<span>Running: {completed}/{p.total}</span><span>{pct}%</span></div>'
            f'<div class="w-full h-1.5 bg-base-deep rounded-full overflow-hidden">'
            f'<div class="h-full bg-warm progress-active" style="width:{pct}%"></div></div></div>'
        )
    else:
        next_str = sched.next_run.strftime("%d/%m %H:%M")
        sched_color = "text-warn" if sched.is_overdue else "text-txt-2"
        run_status_html = (
            f'<div class="mt-3 text-xs text-txt-3 flex items-center justify-between">'
            f'<span>Next run ({escape(sched.mode)} {escape(sched.schedule_time)}):</span>'
            f'<span class="font-mono {sched_color}">{next_str} ({escape(sched.countdown_human)})</span></div>'
        )

    total_err = sum(t["errors"] for t in tasks.values())
    err_note = (
        f'<span class="text-err font-mono text-xs">{total_err} gateway error(s)</span>'
        if total_err
        else '<span class="text-ok font-mono text-xs">0 gateway errors</span>'
    )

    return HTMLResponse(
        '<div class="space-y-6">'
        # Health Strip
        '<div class="glass px-5 py-3.5 flex flex-wrap items-center justify-between gap-4">'
        '<div class="flex flex-wrap items-center gap-6">'
        f'{_pill("Immich", health["immich"])}'
        f'{_pill("oMLX (M3 Max)", health["omlx"], ml["embed_model"])}'
        f'{_pill("Local ML", health["local_ml"], "Faces + OCR gate")}'
        '</div>'
        f'{err_note}'
        '</div>'

        # 3 Pillar Cards
        '<div class="grid grid-cols-1 md:grid-cols-3 gap-5">'

        # Pillar 1: Smart Search
        '<div class="glass p-5 flex flex-col justify-between">'
        '<div>'
        '<div class="flex items-center justify-between mb-3">'
        '<span class="font-display text-sm font-semibold text-txt">1. Smart Search</span>'
        f'<span class="text-[11px] font-mono px-2 py-0.5 rounded bg-base-deep text-ok border border-edge">{escape(clip_mode_lbl)}</span>'
        '</div>'
        '<p class="text-xs text-txt-3 mb-4">Multimodal embeddings for natural-language photo search.</p>'
        '<div class="grid grid-cols-2 gap-3 text-xs font-mono">'
        f'<div class="bg-base-deep p-2.5 rounded border border-edge"><div class="text-txt-3">Images</div><div class="text-lg text-txt font-bold mt-0.5">{cv["count"]}</div><div class="text-txt-3 text-[11px]">{cv_ms} avg</div></div>'
        f'<div class="bg-base-deep p-2.5 rounded border border-edge"><div class="text-txt-3">Searches</div><div class="text-lg text-txt font-bold mt-0.5">{ct["count"]}</div><div class="text-txt-3 text-[11px]">{ct_ms} avg</div></div>'
        '</div></div>'
        f'<div class="mt-3 pt-2.5 border-t border-edge text-[11px] font-mono text-txt-3 flex justify-between"><span>Faces (local)</span><span class="text-txt-2">{faces["count"]} reqs</span></div>'
        '</div>'

        # Pillar 2: OCR
        '<div class="glass p-5 flex flex-col justify-between">'
        '<div>'
        '<div class="flex items-center justify-between mb-3">'
        '<span class="font-display text-sm font-semibold text-txt">2. OCR (Text)</span>'
        f'<span class="text-[11px] font-mono px-2 py-0.5 rounded bg-base-deep text-warm border border-edge">{escape(ocr_mode_lbl)}</span>'
        '</div>'
        '<p class="text-xs text-txt-3 mb-4">Extracts text from receipts, signs, and screenshots.</p>'
        '<div class="grid grid-cols-2 gap-3 text-xs font-mono">'
        f'<div class="bg-base-deep p-2.5 rounded border border-edge"><div class="text-txt-3">Total OCR</div><div class="text-lg text-txt font-bold mt-0.5">{ocr["count"]}</div><div class="text-txt-3 text-[11px]">Gate skip: {skip_pct}</div></div>'
        f'<div class="bg-base-deep p-2.5 rounded border border-edge"><div class="text-txt-3">VLM Calls</div><div class="text-lg text-txt font-bold mt-0.5">{ocr_vlm["count"]}</div><div class="text-txt-3 text-[11px]">{vlm_ms} avg</div></div>'
        '</div></div>'
        '<div class="mt-3 pt-2.5 border-t border-edge text-[11px] text-txt-3">Test side-by-side in the <b class="text-txt-2">Playground</b> tab before enabling VLM OCR.</div>'
        '</div>'

        # Pillar 3: Photo Descriptions
        '<div class="glass p-5 flex flex-col justify-between">'
        '<div>'
        '<div class="flex items-center justify-between mb-3">'
        '<span class="font-display text-sm font-semibold text-txt">3. Descriptions</span>'
        f'<span class="text-[11px] font-mono px-2 py-0.5 rounded bg-base-deep text-txt-2 border border-edge">{"Running" if is_running else "Idle"}</span>'
        '</div>'
        '<p class="text-xs text-txt-3 mb-4">Rich Portuguese captions enriched with EXIF, faces, and OCR.</p>'
        '<div class="grid grid-cols-2 gap-3 text-xs font-mono">'
        f'<div class="bg-base-deep p-2.5 rounded border border-edge"><div class="text-txt-3">Described</div><div class="text-lg text-ok font-bold mt-0.5">{db_stats.get("done", 0):,}</div><div class="text-txt-3 text-[11px]">total assets</div></div>'
        f'<div class="bg-base-deep p-2.5 rounded border border-edge"><div class="text-txt-3">Failed</div><div class="text-lg {"text-err" if db_stats.get("failed", 0) else "text-txt"} font-bold mt-0.5">{db_stats.get("failed", 0)}</div><div class="text-txt-3 text-[11px]">skipped: {db_stats.get("skipped", 0)}</div></div>'
        '</div></div>'
        f'{run_status_html}'
        '</div>'

        '</div></div>'
    )


@app.post("/settings/unified", response_class=HTMLResponse)
async def save_unified_settings(request: Request):
    """Explicit Save handler for all Hub settings (ML Gateway + Descriptions + Schedule + Advanced)."""
    form = await request.form()
    errors = []

    # 1. Description & Schedule & Quality Gate keys in DEFAULT_CONFIG
    for key in DEFAULT_CONFIG:
        if key in form:
            if key in ("schedule_mode", "schedule_time"):
                val = str(form[key]).strip()
                if key == "schedule_mode" and val in ("daily", "interval"):
                    state_db.set_config(key, val)
                elif key == "schedule_time" and val:
                    state_db.set_config(key, val)
                continue
            value, error = _validate_config_value(key, form[key])
            if error:
                errors.append(f"{key} {error}")
                continue
            state_db.set_config(key, value)
    state_db.set_config("overwrite_existing", "true" if "overwrite_existing" in form else "false")
    state_db.set_config("quality_gate_enabled", "true" if "quality_gate_enabled" in form else "false")

    # 2. ML Gateway keys
    if "ml_clip_mode" in form and str(form["ml_clip_mode"]).strip().lower() in ("omlx", "passthrough"):
        state_db.set_config("ml_clip_mode", str(form["ml_clip_mode"]).strip().lower())
    if "ml_ocr_mode" in form and str(form["ml_ocr_mode"]).strip().lower() in ("passthrough", "vlm_gated"):
        state_db.set_config("ml_ocr_mode", str(form["ml_ocr_mode"]).strip().lower())
    if "ml_embed_model" in form and str(form["ml_embed_model"]).strip():
        state_db.set_config("ml_embed_model", str(form["ml_embed_model"]).strip())
    if "ml_embed_query_prefix" in form:
        state_db.set_config("ml_embed_query_prefix", str(form["ml_embed_query_prefix"]))
    if "ml_embed_concurrency" in form:
        try:
            c = max(1, min(8, int(str(form["ml_embed_concurrency"]).strip())))
            state_db.set_config("ml_embed_concurrency", str(c))
        except ValueError:
            errors.append("ml_embed_concurrency must be 1-8")
    if "ml_ocr_vlm_model" in form and str(form["ml_ocr_vlm_model"]).strip():
        state_db.set_config("ml_ocr_vlm_model", str(form["ml_ocr_vlm_model"]).strip())
    if "ml_ocr_vlm_concurrency" in form:
        try:
            c = max(1, min(4, int(str(form["ml_ocr_vlm_concurrency"]).strip())))
            state_db.set_config("ml_ocr_vlm_concurrency", str(c))
        except ValueError:
            errors.append("ml_ocr_vlm_concurrency must be 1-4")
    if "ml_ocr_vlm_max_dim" in form:
        try:
            d = max(512, min(4096, int(str(form["ml_ocr_vlm_max_dim"]).strip())))
            state_db.set_config("ml_ocr_vlm_max_dim", str(d))
        except ValueError:
            errors.append("ml_ocr_vlm_max_dim must be 512-4096")
    if "ml_ocr_gate_min_score" in form:
        try:
            gs = max(0.0, min(0.99, float(str(form["ml_ocr_gate_min_score"]).strip())))
            state_db.set_config("ml_ocr_gate_min_score", f"{gs:.2f}")
        except ValueError:
            errors.append("ml_ocr_gate_min_score must be 0.0-0.99")
    state_db.set_config("ml_ocr_vlm_fallback", "true" if "ml_ocr_vlm_fallback" in form else "false")
    if "ml_upstream_url" in form and str(form["ml_upstream_url"]).strip():
        state_db.set_config("ml_upstream_url", str(form["ml_upstream_url"]).strip())

    state_db.set_config("cleaner_enabled", "true" if "cleaner_enabled" in form else "false")
    state_db.set_config("cleaner_auto_archive", "true" if "cleaner_auto_archive" in form else "false")
    state_db.set_config("cleaner_use_vlm", "true" if "cleaner_use_vlm" in form else "false")
    if "cleaner_vlm_model" in form and str(form["cleaner_vlm_model"]).strip():
        state_db.set_config("cleaner_vlm_model", str(form["cleaner_vlm_model"]).strip())
    build_engine()
    ml_gateway.resolve_settings()

    if errors:
        return HTMLResponse(
            f'<span class="text-err text-xs font-mono">Saved with warnings: {escape("; ".join(errors))}</span>'
        )
    return HTMLResponse(
        '<span class="text-ok text-xs font-mono">All settings saved ✓</span>'
        '<script>if(window.markSettingsClean)window.markSettingsClean();</script>'
    )


@app.post("/playground/search", response_class=HTMLResponse)
async def playground_search(request: Request):
    """Visual Semantic Search playground: calls Immich /search/smart and renders top 8 photos."""
    form = await request.form()
    query = str(form.get("query", "")).strip()
    if not query:
        return HTMLResponse('<span class="text-warn text-xs font-mono">Digite uma busca primeiro.</span>')

    t0 = _time.monotonic()
    try:
        r = await immich.client.post(
            f"{immich.api_url}/search/smart",
            json={"query": query, "type": "IMAGE", "size": 8},
        )
        r.raise_for_status()
        items = r.json().get("assets", {}).get("items", [])
        ms = round((_time.monotonic() - t0) * 1000.0, 1)
        if not items:
            return HTMLResponse(
                f'<div class="text-txt-3 text-xs font-mono">Nenhum resultado encontrado ({ms} ms).</div>'
            )
        cards = []
        for a in items:
            aid = a["id"]
            fname = escape((a.get("originalFileName") or aid[:8])[:26])
            dt = escape((a.get("fileCreatedAt") or "")[:10])
            cards.append(
                '<div class="bg-base-deep rounded-lg overflow-hidden border border-edge">'
                f'<img src="/assets/{escape(aid)}/thumbnail" class="w-full h-36 object-cover" loading="lazy">'
                '<div class="p-2 text-[11px] font-mono">'
                f'<div class="text-txt-2 truncate" title="{fname}">{fname}</div>'
                f'<div class="text-txt-3">{dt}</div>'
                '</div></div>'
            )
        return HTMLResponse(
            '<div class="space-y-3">'
            f'<div class="text-xs font-mono text-ok">Top {len(items)} results for "{escape(query)}" · {ms} ms</div>'
            f'<div class="grid grid-cols-2 sm:grid-cols-4 gap-3">{"".join(cards)}</div>'
            '</div>'
        )
    except Exception as e:
        return HTMLResponse(f'<div class="text-err text-xs font-mono">Search error: {escape(str(e))}</div>')


@app.post("/playground/ocr", response_class=HTMLResponse)
async def playground_ocr(request: Request):
    """Side-by-side playground comparing Local PP-OCRv5 vs Gated VLM OCR on a real photo with text."""
    form = await request.form()
    asset_id = str(form.get("asset_id", "")).strip()
    try:
        source_note = "Asset informado"
        img_bytes = None
        if asset_id:
            img_bytes = await immich.get_thumbnail(asset_id)
        else:
            candidates = await asyncio.to_thread(_pick_random_ocr_asset_ids, 8)
            for cand in candidates:
                b = await immich.get_thumbnail(cand)
                if b:
                    asset_id = cand
                    img_bytes = b
                    source_note = "Foto aleatória com texto (via asset_ocr)"
                    break
            if not img_bytes:
                sr = await immich.client.post(
                    f"{immich.api_url}/search/metadata",
                    json={"type": "IMAGE", "size": 50},
                )
                sr.raise_for_status()
                items = sr.json().get("assets", {}).get("items", [])
                if not items:
                    return HTMLResponse('<span class="text-warn text-xs">No image assets found.</span>')
                asset_id = random.choice(items)["id"]
                img_bytes = await immich.get_thumbnail(asset_id)
                source_note = "Foto aleatória recente"
        if not img_bytes:
            return HTMLResponse(f'<span class="text-err text-xs">Could not fetch thumbnail for {escape(asset_id)}</span>')

        cfg = ml_gateway.resolve_settings()
        ocr_spec = {
            "detection": {"modelName": "LATIN__PP-OCRv5_mobile", "options": {"minScore": 0.5, "maxResolution": 736}},
            "recognition": {"modelName": "LATIN__PP-OCRv5_mobile", "options": {"minScore": 0.9}},
        }

        t_local = _time.monotonic()
        try:
            local_resp = await ml_gateway._forward_upstream({"ocr": ocr_spec}, img_bytes, None, cfg, record_metrics=False)
            local_lines = (local_resp.get("ocr") or {}).get("text") or []
            local_ms = round((_time.monotonic() - t_local) * 1000.0, 1)
            local_html = (
                f'<pre class="text-xs font-mono text-txt-2 whitespace-pre-wrap">{escape(chr(10).join(local_lines))}</pre>'
                if local_lines
                else '<span class="text-txt-3 text-xs italic">(no text detected)</span>'
            )
        except Exception as e:
            local_ms = round((_time.monotonic() - t_local) * 1000.0, 1)
            local_html = f'<span class="text-err text-xs font-mono">{escape(str(e))}</span>'

        t_vlm = _time.monotonic()
        try:
            vlm_ocr, _ = await ml_gateway._handle_ocr_vlm_gated(ocr_spec, img_bytes, cfg)
            vlm_lines = vlm_ocr.get("text") or []
            vlm_ms = round((_time.monotonic() - t_vlm) * 1000.0, 1)
            vlm_html = (
                f'<pre class="text-xs font-mono text-txt whitespace-pre-wrap">{escape(chr(10).join(vlm_lines))}</pre>'
                if vlm_lines
                else '<span class="text-txt-3 text-xs italic">(gate skipped / no readable text)</span>'
            )
        except Exception as e:
            vlm_ms = round((_time.monotonic() - t_vlm) * 1000.0, 1)
            vlm_html = f'<span class="text-err text-xs font-mono">{escape(str(e))}</span>'

        return HTMLResponse(
            '<div class="glass p-4 space-y-4">'
            '<div class="flex items-center gap-4">'
            f'<img src="/assets/{escape(asset_id)}/thumbnail" class="w-36 h-36 object-cover rounded-lg border border-edge">'
            '<div class="text-xs font-mono space-y-1">'
            f'<div class="text-txt-3">{escape(source_note)}</div>'
            f'<div class="text-txt-3">Asset ID: <span class="text-txt-2">{escape(asset_id)}</span></div>'
            f'<div class="text-txt-3">VLM Model: <span class="text-warm">{escape(cfg.ocr_vlm_model)}</span></div>'
            '</div></div>'
            '<div class="grid grid-cols-1 sm:grid-cols-2 gap-4">'
            '<div class="bg-base-deep p-3 rounded-lg border border-edge space-y-2">'
            f'<div class="text-xs font-mono text-txt-3">Local PP-OCRv5 · <span class="text-txt-2">{local_ms} ms</span></div>'
            f'{local_html}</div>'
            '<div class="bg-base-deep p-3 rounded-lg border border-edge space-y-2">'
            f'<div class="text-xs font-mono text-warm">Gated VLM OCR ({escape(cfg.ocr_vlm_model)}) · <span class="text-txt-2">{vlm_ms} ms</span></div>'
            f'{vlm_html}</div>'
            '</div></div>'
        )
    except Exception as e:
        return HTMLResponse(f'<div class="text-err text-xs font-mono">Error: {escape(str(e))}</div>')

# --- TikTok Cleaner Routes ---


@app.get("/cleaner/panel", response_class=HTMLResponse)
async def cleaner_panel():
    counts = cleaner.get_counts()
    pending = cleaner.get_items(status="pending", limit=40)
    auto = state_db.get_config("cleaner_auto_archive", "false").lower() == "true"
    mode_badge = (
        '<span class="text-warm font-mono text-xs">Auto-Archive ON</span>'
        if auto
        else '<span class="text-ok font-mono text-xs">Dry-Run (Review Queue)</span>'
    )
    running = cleaner.progress.running
    if running:
        p = cleaner.progress
        status_line = (
            '<div class="space-y-2 mt-1">'
            '<div class="flex items-center gap-2 text-xs font-mono text-warm">'
            '<span class="dot dot-warn dot-pulse"></span>'
            f'<span>{escape(p.message)} (scanned: {p.scanned} · candidates: {p.candidates} · confirmed: {p.confirmed})</span>'
            '</div>'
            '<div class="w-full h-1.5 bg-base-deep rounded-full overflow-hidden">'
            '<div class="h-full bg-warm progress-active w-full"></div>'
            '</div></div>'
        )
    else:
        status_line = f'<span class="text-txt-3 font-mono text-xs">{escape(cleaner.progress.message)}</span>'

    cards = []
    for item in pending:
        aid = escape(item["asset_id"])
        fname = escape((item["filename"] or aid[:12])[:40])
        dt = escape((item["file_created_at"] or "")[:10])
        mreason = escape(item["match_reason"] or "")
        vreason = escape(item["vlm_reason"] or "")
        acct = escape(item.get("account_label") or "Primary")
        cards.append(
            '<div class="bg-base-deep rounded-lg p-3 border border-edge flex flex-wrap sm:flex-nowrap items-center justify-between gap-4">'
            '<div class="flex items-center gap-3 min-w-0">'
            f'<img src="/assets/{aid}/thumbnail" class="w-16 h-16 object-cover rounded border border-edge shrink-0" loading="lazy">'
            '<div class="text-xs space-y-1 min-w-0">'
            f'<div class="font-mono text-txt truncate">{fname} <span class="text-txt-3">· {dt} · {acct}</span></div>'
            f'<div class="text-txt-3">{mreason}</div>'
            f'<div class="text-warm">{vreason}</div>'
            '</div></div>'
            '<div class="flex gap-2 shrink-0">'
            f'<button hx-post="/cleaner/archive/{aid}" hx-target="#cleaner-panel" hx-swap="innerHTML" class="btn btn-primary btn-sm">Archive</button>'
            f'<button hx-post="/cleaner/dismiss/{aid}" hx-target="#cleaner-panel" hx-swap="innerHTML" class="btn btn-ghost btn-sm">Not TikTok</button>'
            '</div></div>'
        )

    list_html = (
        f'<div class="space-y-3">{"".join(cards)}</div>'
        if cards
        else '<p class="text-xs text-txt-3 font-mono">No pending TikTok candidates. Click "Scan Now" to check your library.</p>'
    )
    archive_all_btn = (
        f'<button hx-post="/cleaner/archive-all" hx-target="#cleaner-panel" hx-swap="innerHTML" '
        f'hx-confirm="Archive all {counts["pending"]} pending TikTok video(s) in Immich?" '
        f'class="btn btn-ghost btn-sm text-warm">Archive All ({counts["pending"]})</button>'
        if counts["pending"] > 0
        else ""
    )

    scan_btn = (
        '<button disabled class="btn btn-primary btn-sm opacity-60 cursor-wait">Scanning...</button>'
        '<button hx-post="/cleaner/stop" hx-target="#cleaner-panel" hx-swap="innerHTML" class="btn btn-ghost btn-sm text-err">Stop</button>'
        if running
        else '<button hx-post="/cleaner/scan" hx-target="#cleaner-panel" hx-swap="innerHTML" class="btn btn-primary btn-sm">Scan Now</button>'
    )
    return HTMLResponse(
        '<div class="space-y-5">'
        '<div class="glass p-5 flex flex-wrap items-center justify-between gap-4">'
        '<div class="space-y-1">'
        f'<div class="flex items-center gap-3"><h2 class="font-display text-base font-semibold text-txt">TikTok Video Cleaner</h2>{mode_badge}</div>'
        f'<div>{status_line}</div>'
        '<div class="text-xs font-mono text-txt-3 flex gap-4 pt-1">'
        f'<span>Pending: <b class="text-warm">{counts["pending"]}</b></span>'
        f'<span>Archived: <b class="text-ok">{counts["archived"]}</b></span>'
        f'<span>Dismissed: <b class="text-txt-2">{counts["dismissed"]}</b></span>'
        '</div></div>'
        '<div class="flex flex-wrap gap-2">'
        f'{scan_btn}'
        f'{archive_all_btn}'
        '</div></div>'
        f'<div class="glass p-5 space-y-3"><h3 class="font-display text-sm font-semibold text-txt">Review Queue</h3>{list_html}</div>'
        '</div>'
    )


@app.post("/cleaner/scan", response_class=HTMLResponse)
async def cleaner_start_scan():
    global _cleaner_task
    if not (_cleaner_task and not _cleaner_task.done()):
        _cleaner_task = asyncio.create_task(cleaner.run_scan())
        await asyncio.sleep(0.2)
    return await cleaner_panel()




@app.post("/cleaner/stop", response_class=HTMLResponse)
async def cleaner_stop_scan():
    cleaner.stop()
    await asyncio.sleep(0.1)
    return await cleaner_panel()


@app.post("/cleaner/archive/{asset_id}", response_class=HTMLResponse)
async def cleaner_archive_one(asset_id: str):
    await cleaner.archive_assets([asset_id])
    return await cleaner_panel()


@app.post("/cleaner/dismiss/{asset_id}", response_class=HTMLResponse)
async def cleaner_dismiss_one(asset_id: str):
    cleaner.dismiss_asset(asset_id)
    return await cleaner_panel()


@app.post("/cleaner/archive-all", response_class=HTMLResponse)
async def cleaner_archive_all():
    ids = [i["asset_id"] for i in cleaner.get_items(status="pending", limit=500)]
    if ids:
        await cleaner.archive_assets(ids)
    return await cleaner_panel()


def _render_cleaner_accounts(flash_msg: str = "", flash_err: str = "") -> HTMLResponse:
    accounts = cleaner.list_accounts(include_secrets=False) if cleaner else []
    rows_html = [
        '<div class="flex items-center justify-between bg-base-deep rounded px-3 py-2 border border-edge text-xs">'
        '<div><span class="font-mono text-txt font-medium">Primary</span> '
        '<span class="text-txt-3 font-mono">(IMMICH_API_KEY env)</span></div>'
        '<span class="text-ok font-mono">Active</span></div>'
    ]
    for acc in accounts:
        lbl = escape(acc["label"])
        last4 = escape(acc["api_key_last4"])
        aid = acc["id"]
        rows_html.append(
            '<div class="flex items-center justify-between bg-base-deep rounded px-3 py-2 border border-edge text-xs">'
            f'<div><span class="font-mono text-txt font-medium">{lbl}</span> '
            f'<span class="text-txt-3 font-mono">(****{last4})</span></div>'
            f'<button hx-post="/cleaner/accounts/{aid}/delete" hx-target="#cleaner-accounts-panel" hx-swap="innerHTML" '
            f'hx-confirm="Remove account {lbl} from TikTok Cleaner?" '
            'class="btn btn-ghost btn-sm text-err">Remove</button></div>'
        )
    flash = ""
    if flash_msg:
        flash = f'<div class="text-xs font-mono text-ok">{escape(flash_msg)}</div>'
    elif flash_err:
        flash = f'<div class="text-xs font-mono text-err">{escape(flash_err)}</div>'

    return HTMLResponse(
        '<div class="glass p-5 space-y-4">'
        '<div>'
        '<h3 class="font-display text-sm font-semibold text-txt">Immich Accounts (Multi-User Cleaner)</h3>'
        '<p class="text-xs text-txt-3 mt-0.5">Add additional Immich user API keys (encrypted at rest) so daily scans also clean family libraries.</p>'
        '</div>'
        f'{flash}'
        f'<div class="space-y-2">{"".join(rows_html)}</div>'
        '<form hx-post="/cleaner/accounts" hx-target="#cleaner-accounts-panel" hx-swap="innerHTML" '
        'class="flex flex-wrap gap-2 pt-2 border-t border-edge">'
        '<input name="label" type="text" placeholder="Account name (optional, auto-detected)" class="input-field flex-1 min-w-[160px] text-xs">'
        '<input name="api_key" type="password" required placeholder="Immich user API key" class="input-field flex-1 min-w-[220px] font-mono text-xs">'
        '<button type="submit" class="btn btn-primary btn-sm">Add Account</button>'
        '</form></div>'
    )


@app.get("/cleaner/accounts", response_class=HTMLResponse)
async def cleaner_accounts_get():
    return _render_cleaner_accounts()


@app.post("/cleaner/accounts", response_class=HTMLResponse)
async def cleaner_accounts_add(request: Request):
    form = await request.form()
    label = str(form.get("label") or "").strip()
    api_key = str(form.get("api_key") or "").strip()
    if not api_key:
        return _render_cleaner_accounts(flash_err="API key is required.")
    try:
        user_info = await cleaner.validate_api_key(api_key)
        resolved_label = label or user_info.get("name") or user_info.get("email") or "User"
        cleaner.add_account(resolved_label, api_key)
        return _render_cleaner_accounts(flash_msg=f"Account '{resolved_label}' verified and saved.")
    except Exception as e:
        return _render_cleaner_accounts(flash_err=f"API key validation failed: {e}")


@app.post("/cleaner/accounts/{account_id}/delete", response_class=HTMLResponse)
async def cleaner_accounts_delete(account_id: int):
    cleaner.delete_account(account_id)
    return _render_cleaner_accounts(flash_msg="Account removed.")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=PORT)

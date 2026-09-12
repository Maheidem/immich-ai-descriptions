#!/usr/bin/env python3
"""Tests for run_batch()'s bounded provider-recovery window.

Runs either way:

    python3 -m pytest tests/test_recovery_window.py -q     # if pytest exists
    python3 tests/test_recovery_window.py                  # plain stdlib

These drive the REAL ProcessingEngine.run_batch(), its real worker/supervisor/
wait-loop coroutines and a real (temporary) SQLite StateDB.  Only the two
outward-facing calls are stubbed: ImmichClient.get_all_image_assets() and
ProcessingEngine.process_asset() (the LLM+Immich round trip), plus
LLMPool.check_provider_health() so the supervisor's probe is a flag rather than
a socket.  Nothing touches the network or the production DB.

Speed seam: the batch's real timings are minutes (165s of in-worker backoff, a
30s supervisor cycle, a 75s recovery window), so the tests shorten the
module-level knobs in engine.py — BACKOFF_SCHEDULE, MAX_BACKOFF_ROUNDS,
SUPERVISOR_INTERVAL, RECOVERY_GRACE, STALL_LIMIT.  Those are plain module
constants read (never assigned) by the code under test, so patching them
changes durations only, not control flow.  The wait loop's own 1s poll cadence
is deliberately NOT patched — every test pays it.
"""

import asyncio
import os
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import engine as eng  # noqa: E402


class FakeImmich:
    """Stands in for ImmichClient: run_batch only calls this one method."""

    def __init__(self, assets):
        self.assets = assets

    async def get_all_image_assets(self, since=None):
        return [dict(a) for a in self.assets]


class Harness:
    """A real engine over a temp DB, one provider, and stubbed I/O."""

    def __init__(self, n_assets=3, concurrency=1):
        self.tmp = tempfile.TemporaryDirectory(prefix="cad-test-")
        self.db = eng.StateDB(os.path.join(self.tmp.name, "state.db"))
        self.pid = self.db.add_provider({
            "url": "http://127.0.0.1:9/v1",   # never contacted
            "model": "test-model",
            "concurrency": concurrency,
            "timeout": 5,
            "enabled": 1,
        })
        provider = self.db.get_provider(self.pid, include_secrets=True)
        self.pool = eng.LLMPool([provider])
        self.assets = [{"id": f"asset-{i}"} for i in range(n_assets)]
        self.engine = eng.ProcessingEngine(
            self.db, FakeImmich(self.assets), self.pool, eng.PromptBuilder(),
        )
        self.healthy = False           # what check_provider_health reports
        self.processed = []            # asset ids the stub "described"
        self.pool.check_provider_health = self._health

    async def _health(self, provider_id):
        return self.healthy

    def set_process(self, fn):
        self.engine.process_asset = fn

    def rows(self):
        return {
            r["asset_id"]: dict(r) for r in
            self.db.conn.execute("SELECT * FROM processed").fetchall()
        }

    async def close(self):
        await self.pool.close()
        self.db.close()
        self.tmp.cleanup()


async def watch_messages(engine, out, stop):
    """Sample progress.message the way the UI's 2s poll does."""
    while not stop.is_set():
        if engine.progress.message:
            out.append(engine.progress.message)
        await asyncio.sleep(0.1)


class RecoveryWindowTest(unittest.TestCase):

    def setUp(self):
        self._saved = {
            k: getattr(eng, k) for k in (
                "BACKOFF_SCHEDULE", "MAX_BACKOFF_ROUNDS",
                "SUPERVISOR_INTERVAL", "RECOVERY_GRACE", "STALL_LIMIT",
            )
        }
        # Worker backoff: 2 rounds of 50ms, so a provider "exhausts" fast.
        eng.BACKOFF_SCHEDULE = [0.05]
        eng.MAX_BACKOFF_ROUNDS = 2
        eng.SUPERVISOR_INTERVAL = 0.25
        eng.RECOVERY_GRACE = 5.0
        eng.STALL_LIMIT = 60.0

    def tearDown(self):
        for k, v in self._saved.items():
            setattr(eng, k, v)

    # --- (a) the regression this whole change exists to prevent -------------
    def test_exhausted_provider_recovers_within_window(self):
        async def scenario():
            h = Harness(n_assets=3, concurrency=1)
            try:
                async def process(asset, provider_id=None):
                    if not h.healthy:
                        raise eng.ProviderTransientError(
                            "connection refused", server_error=False,
                        )
                    h.processed.append(asset["id"])
                    return "done"
                h.set_process(process)

                async def bring_endpoint_back():
                    # Later than the wait loop's first starved tick (~1s), so
                    # the run genuinely has to survive the starved state.
                    await asyncio.sleep(2.0)
                    h.healthy = True

                msgs, stop = [], asyncio.Event()
                watcher = asyncio.create_task(
                    watch_messages(h.engine, msgs, stop))
                revive = asyncio.create_task(bring_endpoint_back())
                t0 = time.monotonic()
                stats = await asyncio.wait_for(h.engine.run_batch(resume=True),
                                               timeout=40)
                elapsed = time.monotonic() - t0
                stop.set()
                await watcher
                await revive
                return stats, elapsed, msgs, h.rows(), list(h.processed)
            finally:
                await h.close()

        stats, elapsed, msgs, rows, processed = asyncio.run(scenario())

        self.assertEqual(stats["done"], 3, f"stats={stats}")
        self.assertEqual(stats["failed"], 0, f"stats={stats}")
        self.assertEqual(sorted(processed),
                         ["asset-0", "asset-1", "asset-2"])
        for asset_id, row in rows.items():
            self.assertNotIn("all_providers_exhausted", row["error"] or "",
                             f"{asset_id} was written off: {row}")
        # The recovery window was actually entered and shown to the operator.
        self.assertTrue(
            any("waiting" in m and "come back" in m for m in msgs),
            f"no countdown was ever published; messages={msgs}",
        )
        self.assertTrue(elapsed < 20, f"took {elapsed:.1f}s")

    # --- (b) never recovers: bounded, and the queue is written off ----------
    def test_unrecoverable_provider_ends_run_within_bound(self):
        eng.RECOVERY_GRACE = 2.0

        async def scenario():
            h = Harness(n_assets=3, concurrency=1)
            try:
                async def process(asset, provider_id=None):
                    raise eng.ProviderTransientError(
                        "connection refused", server_error=False,
                    )
                h.set_process(process)
                t0 = time.monotonic()
                stats = await asyncio.wait_for(h.engine.run_batch(resume=True),
                                               timeout=40)
                return stats, time.monotonic() - t0, h.rows(), \
                    h.engine.progress.message
            finally:
                await h.close()

        stats, elapsed, rows, message = asyncio.run(scenario())

        self.assertEqual(stats["failed"], 3, f"stats={stats}")
        self.assertEqual(stats["done"], 0, f"stats={stats}")
        self.assertEqual(len(rows), 3)
        for row in rows.values():
            self.assertEqual(row["status"], "failed")
            self.assertIn("all_providers_exhausted", row["error"])
            self.assertIn("no provider recovered within", row["error"])
        self.assertIn("Batch ended early", message)
        # backoff (~0.1s) + first starved tick (1s) + grace (2s) + slack
        self.assertTrue(elapsed < 12, f"took {elapsed:.1f}s, not bounded")

    # --- (c) Stop during the recovery window returns promptly --------------
    def test_stop_during_recovery_window_returns_promptly(self):
        eng.RECOVERY_GRACE = 30.0     # would otherwise hold the run 30s

        async def scenario():
            h = Harness(n_assets=3, concurrency=1)
            try:
                async def process(asset, provider_id=None):
                    raise eng.ProviderTransientError(
                        "connection refused", server_error=False,
                    )
                h.set_process(process)

                stopped_at = {}

                async def stop_once_waiting():
                    while "waiting" not in h.engine.progress.message:
                        await asyncio.sleep(0.05)
                    stopped_at["t"] = time.monotonic()
                    h.engine.stop()

                stopper = asyncio.create_task(stop_once_waiting())
                stats = await asyncio.wait_for(h.engine.run_batch(resume=True),
                                               timeout=40)
                await stopper
                return (stats, time.monotonic() - stopped_at["t"], h.rows())
            finally:
                await h.close()

        stats, since_stop, rows = asyncio.run(scenario())

        self.assertTrue(since_stop < 3.0,
                        f"Stop took {since_stop:.1f}s to be honoured")
        # Stop no longer mass-marks the queue failed; unrecorded assets are
        # retried next run (get_processed_ids only excludes done/skipped).
        self.assertEqual(stats["failed"], 0, f"stats={stats}")
        self.assertEqual(rows, {}, f"rows written on Stop: {rows}")

    # --- (d) workers alive but nothing completing: the stall ceiling -------
    def test_stall_ceiling_ends_a_run_whose_workers_never_finish(self):
        eng.STALL_LIMIT = 1.5
        eng.RECOVERY_GRACE = 30.0

        async def scenario():
            h = Harness(n_assets=3, concurrency=1)
            try:
                async def process(asset, provider_id=None):
                    await asyncio.sleep(3600)   # never returns
                    return "done"
                h.set_process(process)
                t0 = time.monotonic()
                stats = await asyncio.wait_for(h.engine.run_batch(resume=True),
                                               timeout=40)
                return stats, time.monotonic() - t0, h.rows(), \
                    h.engine.progress.message
            finally:
                await h.close()

        stats, elapsed, rows, message = asyncio.run(scenario())

        # One asset is in flight (no row — retried next run); the other two
        # are drained.
        self.assertEqual(stats["failed"], 2, f"stats={stats}")
        self.assertEqual(len(rows), 2, f"rows={rows}")
        for row in rows.values():
            self.assertIn("no asset completed in", row["error"])
        self.assertIn("Batch ended early", message)
        self.assertTrue(elapsed < 12, f"took {elapsed:.1f}s, not bounded")

    # --- (e) permanently disabled provider: fail fast, no grace ------------
    def test_permanently_disabled_provider_fails_fast(self):
        eng.RECOVERY_GRACE = 30.0     # must NOT be waited out

        async def scenario():
            h = Harness(n_assets=3, concurrency=1)
            try:
                async def process(asset, provider_id=None):
                    raise eng.ProviderDisabledError("model not found")
                h.set_process(process)
                t0 = time.monotonic()
                stats = await asyncio.wait_for(h.engine.run_batch(resume=True),
                                               timeout=40)
                return stats, time.monotonic() - t0, \
                    h.engine.progress.message, h.rows()
            finally:
                await h.close()

        stats, elapsed, message, rows = asyncio.run(scenario())

        self.assertEqual(stats["failed"], 3, f"stats={stats}")
        self.assertIn("no provider left that can recover", message)
        for row in rows.values():
            self.assertIn("no provider left that can recover", row["error"])
        self.assertTrue(elapsed < 6,
                        f"waited {elapsed:.1f}s on a provider that can't return")

    # --- (f) exhausted but toggled OFF in Settings: fail fast --------------
    def test_exhausted_but_user_disabled_provider_fails_fast(self):
        eng.RECOVERY_GRACE = 30.0
        eng.SUPERVISOR_INTERVAL = 10.0   # keep the supervisor out of it, so
                                         # only the arm-time DB check can see
                                         # the operator's toggle

        async def scenario():
            h = Harness(n_assets=3, concurrency=1)
            try:
                async def process(asset, provider_id=None):
                    # Toggle the provider off in Settings during the outage.
                    h.db.update_provider(h.pid, {"enabled": 0})
                    raise eng.ProviderTransientError(
                        "connection refused", server_error=False,
                    )
                h.set_process(process)
                t0 = time.monotonic()
                stats = await asyncio.wait_for(h.engine.run_batch(resume=True),
                                               timeout=40)
                return stats, time.monotonic() - t0, h.engine.progress.message
            finally:
                await h.close()

        stats, elapsed, message = asyncio.run(scenario())

        self.assertEqual(stats["failed"], 3, f"stats={stats}")
        self.assertIn("no provider left that can recover", message)
        self.assertTrue(elapsed < 6,
                        f"waited {elapsed:.1f}s on a provider the user "
                        f"turned off")


if __name__ == "__main__":
    unittest.main(verbosity=2)

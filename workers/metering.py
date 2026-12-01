"""Metering worker: Redis Stream ``usage-events`` -> Postgres ``usage_events`` + ``usage_hourly``.

Delivery is at-least-once (Redis consumer groups): an event is acknowledged only after its batch
is committed. Duplicates (redelivery after a crash) are harmless because inserts are idempotent on
``event_id`` and the hourly rollup is computed only from rows that were actually inserted, in the
same transaction.

Scaling: run N replicas with different consumer names in the same group; Redis splits the stream
between them. Scale on consumer-group lag (KEDA redis-streams scaler).

Run:  uv run python -m workers.metering   (env: GW_DATABASE_URL, GW_REDIS_URL)
"""

from __future__ import annotations

import asyncio
import logging
import os
import socket
from datetime import UTC, datetime

import asyncpg
from redis.asyncio import Redis
from redis.exceptions import ResponseError

from gateway.telemetry.usage import STREAM, UsageEvent

log = logging.getLogger(__name__)

COLUMNS = [
    "event_id", "request_id", "ts", "tenant_id", "requested_model", "served_by", "route_tier",
    "cache_status", "status", "prompt_tokens", "completion_tokens", "cost_usd",
    "counterfactual_cost_usd", "overhead_ms", "total_ms", "attempts",
]

INSERT_AND_ROLLUP = """
WITH ins AS (
    INSERT INTO usage_events SELECT * FROM tmp_usage
    ON CONFLICT (event_id) DO NOTHING
    RETURNING tenant_id, ts, served_by, cache_status, status, prompt_tokens, completion_tokens,
              cost_usd, counterfactual_cost_usd
)
INSERT INTO usage_hourly AS h (tenant_id, hour, served_by, requests, cache_hits, errors,
                               prompt_tokens, completion_tokens, cost_usd, counterfactual_cost_usd)
SELECT tenant_id, date_trunc('hour', ts), served_by,
       count(*),
       count(*) FILTER (WHERE cache_status LIKE 'hit-%'),
       count(*) FILTER (WHERE status NOT IN ('ok', 'client_disconnect')),
       sum(prompt_tokens), sum(completion_tokens), sum(cost_usd), sum(counterfactual_cost_usd)
FROM ins
GROUP BY 1, 2, 3
ON CONFLICT (tenant_id, hour, served_by) DO UPDATE SET
    requests = h.requests + EXCLUDED.requests,
    cache_hits = h.cache_hits + EXCLUDED.cache_hits,
    errors = h.errors + EXCLUDED.errors,
    prompt_tokens = h.prompt_tokens + EXCLUDED.prompt_tokens,
    completion_tokens = h.completion_tokens + EXCLUDED.completion_tokens,
    cost_usd = h.cost_usd + EXCLUDED.cost_usd,
    counterfactual_cost_usd = h.counterfactual_cost_usd + EXCLUDED.counterfactual_cost_usd
"""


def to_record(e: UsageEvent) -> tuple:
    return (
        e.event_id, e.request_id, datetime.fromtimestamp(e.ts, UTC), e.tenant_id, e.requested_model,
        e.served_by, e.route_tier, e.cache_status, e.status, e.prompt_tokens, e.completion_tokens,
        e.cost_usd, e.counterfactual_cost_usd, e.overhead_ms, e.total_ms, e.attempts,
    )


class MeteringWorker:
    def __init__(
        self,
        redis: Redis,
        pool: asyncpg.Pool,
        *,
        stream: str = STREAM,
        group: str = "metering",
        consumer: str | None = None,
        batch_size: int = 1000,
        block_ms: int = 1000,
        claim_idle_ms: int = 60_000,
    ) -> None:
        self.redis = redis
        self.pool = pool
        self.stream = stream
        self.group = group
        self.consumer = consumer or f"{socket.gethostname()}-{os.getpid()}"
        self.batch_size = batch_size
        self.block_ms = block_ms
        self.claim_idle_ms = claim_idle_ms
        self.processed = 0

    async def ensure_group(self) -> None:
        try:
            # id "0": also process events written before the group existed
            await self.redis.xgroup_create(self.stream, self.group, id="0", mkstream=True)
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    async def run_once(self) -> int:
        """Process one batch; returns how many stream entries were handled."""
        # 1. Take over entries a crashed consumer read but never acknowledged.
        claimed = await self.redis.xautoclaim(
            self.stream, self.group, self.consumer, self.claim_idle_ms, start_id="0-0", count=self.batch_size
        )
        entries = list(claimed[1]) if claimed else []
        # 2. New entries.
        if len(entries) < self.batch_size:
            resp = await self.redis.xreadgroup(
                self.group, self.consumer, {self.stream: ">"},
                count=self.batch_size - len(entries), block=self.block_ms if not entries else None,
            )
            for _, items in resp or []:
                entries.extend(items)
        if not entries:
            return 0

        events, ids = [], []
        for entry_id, fields in entries:
            ids.append(entry_id)
            try:
                events.append(UsageEvent.from_json(fields[b"e"]))
            except Exception as exc:  # poison message: log and ack, never block the stream
                log.error("dropping malformed usage event %s: %s", entry_id, exc)
        if events:
            await self.write(events)
        await self.redis.xack(self.stream, self.group, *ids)
        self.processed += len(ids)
        return len(ids)

    async def write(self, events: list[UsageEvent]) -> None:
        async with self.pool.acquire() as conn, conn.transaction():
            await conn.execute(
                "CREATE TEMP TABLE tmp_usage (LIKE usage_events INCLUDING DEFAULTS) ON COMMIT DROP"
            )
            records = [to_record(e) for e in events]
            await conn.copy_records_to_table("tmp_usage", records=records, columns=COLUMNS)
            await conn.execute(INSERT_AND_ROLLUP)

    async def run_forever(self) -> None:
        await self.ensure_group()
        log.info("metering worker %s consuming %s/%s", self.consumer, self.stream, self.group)
        while True:
            try:
                await self.run_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # DB/Redis hiccup: entries stay pending and are retried
                log.warning("metering batch failed: %s", exc)
                await asyncio.sleep(2)


async def main() -> None:
    from control_plane.db import create_pool, migrate

    logging.basicConfig(level=logging.INFO)
    pool = await create_pool(os.environ["GW_DATABASE_URL"])
    await migrate(pool)
    redis = Redis.from_url(os.environ.get("GW_REDIS_URL", "redis://localhost:6379/0"))
    try:
        await MeteringWorker(redis, pool).run_forever()
    finally:
        await pool.close()
        await redis.aclose()


if __name__ == "__main__":
    asyncio.run(main())

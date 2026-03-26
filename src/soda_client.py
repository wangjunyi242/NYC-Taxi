from __future__ import annotations

import hashlib
import json
import os
import random
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
import math

try:
	from .config import BASE_URL, CACHE_DIR, DATASET_ID, DEFAULT_LIMIT, get_select_clause
except ImportError:
	from config import BASE_URL, CACHE_DIR, DATASET_ID, DEFAULT_LIMIT, get_select_clause


PAGE_SIZE = 1000
DEFAULT_MAX_ATTEMPTS = 80
DEFAULT_STABLE_ORDER_COL = "tpep_pickup_datetime"


class FetchStats:
	def __init__(self) -> None:
		self.pages_fetched = 0
		self.pages_failed = 0
		self.strategy_used = ""
		self.cache_status = "miss"



def _query_hash(
	*,
	limit: int,
	select_cols: list[str] | None,
	where: str | None,
	order_by: str | None,
	strategy: str,
	seed: int,
) -> str:
	payload = {
		"dataset_id": DATASET_ID,
		"limit": int(limit),
		"select_cols": list(select_cols) if select_cols else [],
		"where": where or "",
		"order_by": order_by or "",
		"strategy": strategy,
		"seed": int(seed),
	}
	return hashlib.sha1(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]



def _cache_path(
	*,
	limit: int,
	strategy: str,
	query_hash: str,
) -> Path:
	return CACHE_DIR / f"taxi_{DATASET_ID}_limit{limit}_{strategy}_{query_hash}.parquet"



def _load_cache(path: Path) -> list[dict[str, Any]]:
	if path.suffix == ".parquet":
		import pandas as pd
		df = pd.read_parquet(path)
		rows = df.to_dict(orient="records")
	else:
		with path.open("r", encoding="utf-8") as file:
			rows = json.load(file)
	if not isinstance(rows, list):
		raise ValueError("Cache is not a list")
	return rows



def _save_cache(path: Path, rows: list[dict[str, Any]]) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	if path.suffix == ".parquet":
		import pandas as pd
		df = pd.DataFrame(rows)
		df.to_parquet(path, index=False)
		if os.getenv("SODA_CACHE_DEBUG_JSON", "0") == "1":
			debug_path = path.with_suffix(".json")
			with debug_path.open("w", encoding="utf-8") as file:
				json.dump(rows, file)
		return
	with path.open("w", encoding="utf-8") as file:
		json.dump(rows, file)



def _cache_is_valid(rows: list[dict[str, Any]], limit: int, required_columns: set[str]) -> tuple[bool, str]:
	if len(rows) < limit:
		return False, f"underfilled ({len(rows)} < {limit})"
	if not required_columns:
		return True, "ok"
	for idx, row in enumerate(rows[: min(len(rows), limit)]):
		if not isinstance(row, dict):
			return False, f"row {idx} is not an object"
		missing = [column for column in required_columns if column not in row]
		if missing:
			return False, f"missing required columns {missing[:5]}"
	return True, "ok"



def _build_soql_params(
	*,
	limit: int,
	offset: int,
	select_cols: list[str] | None,
	where: str | None,
	order_by: str | None,
) -> dict[str, Any]:
	params: dict[str, Any] = {
		"$limit": int(limit),
		"$offset": int(offset),
	}
	if select_cols:
		params["$select"] = get_select_clause(select_cols)
	if where:
		params["$where"] = where
	if order_by:
		params["$order"] = order_by
	return params



def _request_with_retry(params: dict[str, Any], retries: int = 4, timeout: float = 30.0) -> list[dict[str, Any]]:
	import requests

	app_token = os.getenv("SOCRATA_APP_TOKEN")
	headers: dict[str, str] = {}
	if app_token:
		headers["X-App-Token"] = app_token

	last_error: Exception | None = None
	for attempt in range(retries + 1):
		try:
			response = requests.get(BASE_URL, params=params, headers=headers, timeout=timeout)
			response.raise_for_status()
			try:
				payload = response.json()
			except Exception as exc:
				raise ValueError("Partial/invalid JSON payload") from exc
			if not isinstance(payload, list):
				raise ValueError("Expected JSON list response")
			if payload and not isinstance(payload[0], dict):
				raise ValueError("Expected list of objects")
			return payload
		except Exception as exc:
			last_error = exc
			if attempt >= retries:
				break
			backoff = 0.5 * (2 ** attempt)
			time.sleep(backoff)

	raise RuntimeError(f"Request failed after retries: {last_error}")



def _fetch_count(where: str | None) -> int | None:
	params = _build_soql_params(limit=1, offset=0, select_cols=None, where=where, order_by=None)
	params["$select"] = "count(*)"
	try:
		rows = _request_with_retry(params)
		if not rows:
			return None
		value = rows[0].get("count")
		if value is None:
			return None
		return int(value)
	except Exception:
		return None



def _fill_until_limit(
	*,
	initial_offsets: list[int],
	limit: int,
	select_cols: list[str] | None,
	where: str | None,
	order_by: str | None,
	max_attempts: int,
	stats: FetchStats,
) -> list[dict[str, Any]]:
	collected: list[dict[str, Any]] = []
	seen_offsets: set[int] = set()
	queue = [max(0, int(offset)) for offset in initial_offsets]
	fallback_offset = 0
	attempts = 0

	while len(collected) < limit and attempts < max_attempts:
		if queue:
			offset = queue.pop(0)
		else:
			offset = fallback_offset
			fallback_offset += PAGE_SIZE

		if offset in seen_offsets:
			attempts += 1
			continue
		seen_offsets.add(offset)

		remaining = limit - len(collected)
		params = _build_soql_params(
			limit=min(PAGE_SIZE, remaining),
			offset=offset,
			select_cols=select_cols,
			where=where,
			order_by=order_by,
		)

		try:
			rows = _request_with_retry(params)
			stats.pages_fetched += 1
		except Exception:
			stats.pages_failed += 1
			attempts += 1
			continue

		if rows:
			collected.extend(rows)
			if len(rows) < params["$limit"]:
				queue.append(offset + PAGE_SIZE)
		else:
			queue.append(offset + PAGE_SIZE)

		attempts += 1

	return collected[:limit]



def _strategy_paged(
	*,
	limit: int,
	select_cols: list[str] | None,
	where: str | None,
	order_by: str | None,
	max_attempts: int,
	stats: FetchStats,
) -> list[dict[str, Any]]:
	pages = max(1, (limit + PAGE_SIZE - 1) // PAGE_SIZE)
	initial_offsets = [index * PAGE_SIZE for index in range(pages)]
	return _fill_until_limit(
		initial_offsets=initial_offsets,
		limit=limit,
		select_cols=select_cols,
		where=where,
		order_by=order_by,
		max_attempts=max_attempts,
		stats=stats,
	)



def _strategy_random_offsets(
	*,
	limit: int,
	select_cols: list[str] | None,
	where: str | None,
	order_by: str | None,
	seed: int,
	max_attempts: int,
	stats: FetchStats,
) -> list[dict[str, Any]]:
	stable_order = order_by or f"{DEFAULT_STABLE_ORDER_COL} ASC"
	row_count = _fetch_count(where)

	pages_needed = max(1, (limit + PAGE_SIZE - 1) // PAGE_SIZE)
	if row_count is None or row_count <= PAGE_SIZE:
		initial_offsets = [index * PAGE_SIZE for index in range(pages_needed)]
	else:
		max_offset = max(0, row_count - PAGE_SIZE)
		max_bucket = max(0, max_offset // PAGE_SIZE)
		bucket_population = list(range(max_bucket + 1))
		rng = random.Random(seed)
		if len(bucket_population) >= pages_needed:
			buckets = sorted(rng.sample(bucket_population, pages_needed))
		else:
			buckets = sorted(rng.choices(bucket_population, k=pages_needed))
		initial_offsets = [int(bucket * PAGE_SIZE) for bucket in buckets]

	return _fill_until_limit(
		initial_offsets=initial_offsets,
		limit=limit,
		select_cols=select_cols,
		where=where,
		order_by=stable_order,
		max_attempts=max_attempts,
		stats=stats,
	)


def _month_windows_2023() -> list[tuple[str, str]]:
	return [
		("2023-01-01T00:00:00", "2023-02-01T00:00:00"),
		("2023-02-01T00:00:00", "2023-03-01T00:00:00"),
		("2023-03-01T00:00:00", "2023-04-01T00:00:00"),
		("2023-04-01T00:00:00", "2023-05-01T00:00:00"),
		("2023-05-01T00:00:00", "2023-06-01T00:00:00"),
		("2023-06-01T00:00:00", "2023-07-01T00:00:00"),
		("2023-07-01T00:00:00", "2023-08-01T00:00:00"),
		("2023-08-01T00:00:00", "2023-09-01T00:00:00"),
		("2023-09-01T00:00:00", "2023-10-01T00:00:00"),
		("2023-10-01T00:00:00", "2023-11-01T00:00:00"),
		("2023-11-01T00:00:00", "2023-12-01T00:00:00"),
		("2023-12-01T00:00:00", "2024-01-01T00:00:00"),
	]


def _row_dedupe_key(row: dict[str, Any]) -> tuple[Any, ...]:
	if ":id" in row:
		return ("id", row.get(":id"))
	return (
		"tuple",
		row.get("tpep_pickup_datetime"),
		row.get("tpep_dropoff_datetime"),
		row.get("trip_distance"),
		row.get("total_amount"),
		row.get("fare_amount"),
	)


def _strategy_random_offsets_stratified(
	*,
	limit: int,
	select_cols: list[str] | None,
	where: str | None,
	seed: int,
	stats: FetchStats,
) -> list[dict[str, Any]]:
	windows = _month_windows_2023()
	per_window_quota = int(math.ceil(limit / len(windows)))
	page_size = max(180, min(400, per_window_quota))
	rng = random.Random(seed)
	started = time.perf_counter()
	request_count = 0

	rows_all: list[dict[str, Any]] = []
	seen_keys: set[tuple[Any, ...]] = set()
	monthly_counts: dict[int, int] = {month: 0 for month in range(1, 13)}

	for month_index, (start_ts, end_ts) in enumerate(windows, start=1):
		month_start = datetime.fromisoformat(start_ts)
		month_end = datetime.fromisoformat(end_ts)
		subwindow = timedelta(days=1)
		max_start_seconds = max(0, int((month_end - month_start - subwindow).total_seconds()))

		contributed = 0
		window_attempts = 0
		max_window_attempts = 8

		while contributed < per_window_quota and len(rows_all) < limit and window_attempts < max_window_attempts:
			remaining_window = per_window_quota - contributed
			limit_now = min(page_size, remaining_window, limit - len(rows_all))
			start_second_offset = rng.randint(0, max_start_seconds) if max_start_seconds > 0 else 0
			sub_start = month_start + timedelta(seconds=start_second_offset)
			sub_end = min(month_end, sub_start + subwindow)
			sub_clause = (
				f"{DEFAULT_STABLE_ORDER_COL} >= '{sub_start.strftime('%Y-%m-%dT%H:%M:%S')}' "
				f"AND {DEFAULT_STABLE_ORDER_COL} < '{sub_end.strftime('%Y-%m-%dT%H:%M:%S')}'"
			)
			window_where = f"({where}) AND ({sub_clause})" if where else sub_clause

			params = _build_soql_params(
				limit=limit_now,
				offset=0,
				select_cols=select_cols,
				where=window_where,
				order_by=f"{DEFAULT_STABLE_ORDER_COL} ASC",
			)

			try:
				request_count += 1
				rows = _request_with_retry(params, retries=2, timeout=15.0)
				stats.pages_fetched += 1
			except Exception:
				stats.pages_failed += 1
				window_attempts += 1
				continue

			added_now = 0
			for row in rows:
				if not isinstance(row, dict):
					continue
				key = _row_dedupe_key(row)
				if key in seen_keys:
					continue
				seen_keys.add(key)
				rows_all.append(row)
				added_now += 1
				if len(rows_all) >= limit:
					break

			contributed += added_now
			window_attempts += 1

		monthly_counts[month_index] += contributed

	if len(rows_all) < limit:
		fill_rows = _strategy_paged(
			limit=limit - len(rows_all),
			select_cols=select_cols,
			where=where,
			order_by=f"{DEFAULT_STABLE_ORDER_COL} ASC",
			max_attempts=DEFAULT_MAX_ATTEMPTS,
			stats=stats,
		)
		for row in fill_rows:
			if not isinstance(row, dict):
				continue
			key = _row_dedupe_key(row)
			if key in seen_keys:
				continue
			seen_keys.add(key)
			rows_all.append(row)
			if len(rows_all) >= limit:
				break

	print(f"[soda_client] stratified month counts: {monthly_counts}")
	if rows_all:
		pickup_values = [row.get("tpep_pickup_datetime") for row in rows_all if isinstance(row, dict) and row.get("tpep_pickup_datetime")]
		if pickup_values:
			print(f"[soda_client] stratified pickup min/max: {min(pickup_values)} -> {max(pickup_values)}")
	print(f"[soda_client] stratified requests={request_count}, elapsed_sec={time.perf_counter() - started:.2f}")

	return rows_all[:limit]



def validate_sample_diversity(rows: list[dict[str, Any]]) -> dict[str, Any]:
	if not rows:
		print("[soda_client] diversity: no rows to validate")
		return {"suspicious": True, "unique_dates": 0, "max_hour_share": 0.0}

	pickup_values = [row.get("tpep_pickup_datetime") for row in rows if isinstance(row, dict)]
	pickup_values = [value for value in pickup_values if value]
	if not pickup_values:
		print("[soda_client] diversity: no tpep_pickup_datetime in sample")
		return {"suspicious": True, "unique_dates": 0, "max_hour_share": 0.0}

	parsed: list[datetime] = []
	for value in pickup_values:
		try:
			parsed.append(datetime.fromisoformat(str(value).replace("Z", "+00:00")))
		except Exception:
			continue

	if not parsed:
		print("[soda_client] diversity: pickup datetime parse failed")
		return {"suspicious": True, "unique_dates": 0, "max_hour_share": 0.0}

	date_counts: dict[str, int] = {}
	hour_counts: dict[int, int] = {}
	dayofweek_counts: dict[int, int] = {}

	for item in parsed:
		date_key = item.date().isoformat()
		date_counts[date_key] = date_counts.get(date_key, 0) + 1
		hour_counts[item.hour] = hour_counts.get(item.hour, 0) + 1
		dayofweek = item.weekday()
		dayofweek_counts[dayofweek] = dayofweek_counts.get(dayofweek, 0) + 1

	total = len(parsed)
	max_hour_share = max(hour_counts.values()) / total if total > 0 else 0.0
	unique_dates = len(date_counts)

	print(
		"[soda_client] diversity summary: "
		f"unique_pickup_dates={unique_dates}, "
		f"pickup_hour_distribution={dict(sorted(hour_counts.items()))}, "
		f"pickup_dayofweek_distribution={dict(sorted(dayofweek_counts.items()))}"
	)

	if unique_dates <= 2 or max_hour_share > 0.40:
		print(
			"[soda_client] WARNING: sample diversity looks suspicious "
			f"(unique_dates={unique_dates}, max_hour_share={max_hour_share:.2%}). "
			"Consider using strategy='random_offsets'."
		)

	return {
		"suspicious": bool(unique_dates <= 2 or max_hour_share > 0.40),
		"unique_dates": unique_dates,
		"max_hour_share": max_hour_share,
	}



def _print_summary(stats: FetchStats, rows: list[dict[str, Any]]) -> None:
	print(
		"[soda_client] summary: "
		f"strategy={stats.strategy_used}, "
		f"cache={stats.cache_status}, "
		f"pages_fetched={stats.pages_fetched}, "
		f"pages_failed={stats.pages_failed}, "
		f"total_rows={len(rows)}"
	)



def fetch_taxi_rows(
	limit: int = 10000,
	select_cols: list[str] | None = None,
	where: str | None = None,
	order_by: str | None = None,
	strategy: str = "auto",
	force: bool = False,
	seed: int = 42,
) -> list[dict[str, Any]]:
	if limit <= 0:
		raise ValueError("limit must be > 0")

	allowed = {"auto", "paged", "random_offsets"}
	if strategy not in allowed:
		raise ValueError(f"strategy must be one of {sorted(allowed)}")

	effective_strategy = strategy
	if strategy == "random_offsets":
		effective_strategy = "random_offsets_stratified"

	query_hash = _query_hash(
		limit=limit,
		select_cols=select_cols,
		where=where,
		order_by=order_by,
		strategy=effective_strategy,
		seed=seed,
	)
	cache_file = _cache_path(limit=limit, strategy=effective_strategy, query_hash=query_hash)
	required_columns = set(select_cols or [])

	stats = FetchStats()
	stats.strategy_used = effective_strategy

	if cache_file.exists() and not force:
		stats.cache_status = "hit"
		try:
			rows = _load_cache(cache_file)
			valid, reason = _cache_is_valid(rows, limit=limit, required_columns=required_columns)
			if valid:
				rows = rows[:limit]
				validate_sample_diversity(rows)
				_print_summary(stats, rows)
				return rows
			print(f"[soda_client] cache invalid: {reason}; refetching")
		except Exception as exc:
			print(f"[soda_client] cache read failed: {exc}; refetching")
	else:
		stats.cache_status = "miss"

	max_attempts = max(DEFAULT_MAX_ATTEMPTS, (limit + PAGE_SIZE - 1) // PAGE_SIZE + 20)

	if strategy == "auto":
		stats.strategy_used = "auto(single->paged)"
		single_params = _build_soql_params(
			limit=limit,
			offset=0,
			select_cols=select_cols,
			where=where,
			order_by=order_by,
		)
		try:
			rows = _request_with_retry(single_params)
			stats.pages_fetched += 1
		except Exception:
			stats.pages_failed += 1
			rows = []

		if len(rows) < limit:
			rows = _strategy_paged(
				limit=limit,
				select_cols=select_cols,
				where=where,
				order_by=order_by,
				max_attempts=max_attempts,
				stats=stats,
			)
	elif strategy == "paged":
		rows = _strategy_paged(
			limit=limit,
			select_cols=select_cols,
			where=where,
			order_by=order_by,
			max_attempts=max_attempts,
			stats=stats,
		)
	else:
		rows = _strategy_random_offsets_stratified(
			limit=limit,
			select_cols=select_cols,
			where=where,
			seed=seed,
			stats=stats,
		)

	rows = rows[:limit]
	diversity = validate_sample_diversity(rows)
	if diversity.get("suspicious") and strategy == "auto" and effective_strategy != "random_offsets_stratified":
		print("[soda_client] diversity suspicious, rerunning once with stratified sampling...")
		stats.strategy_used = f"{stats.strategy_used}->random_offsets_stratified"
		rerun_rows = _strategy_random_offsets_stratified(
			limit=limit,
			select_cols=select_cols,
			where=where,
			seed=seed,
			stats=stats,
		)
		if rerun_rows:
			rows = rerun_rows[:limit]
			diversity = validate_sample_diversity(rows)

	_save_cache(cache_file, rows)
	_print_summary(stats, rows)
	return rows



def fetch_rows(
	limit: int = DEFAULT_LIMIT,
	where: str | None = None,
	select_cols: list[str] | None = None,
	order_by: str | None = None,
	force: bool = False,
) -> list[dict[str, Any]]:
	return fetch_taxi_rows(
		limit=limit,
		select_cols=select_cols,
		where=where,
		order_by=order_by,
		strategy="auto",
		force=force,
		seed=42,
	)


if __name__ == "__main__":
	test_rows = fetch_taxi_rows(limit=1000, strategy="auto", force=True)
	print(f"[soda_client] smoke test rows={len(test_rows)}")

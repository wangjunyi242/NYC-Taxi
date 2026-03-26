from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DATETIME_COLUMNS = ["tpep_pickup_datetime", "tpep_dropoff_datetime"]
NUMERIC_COLUMNS = ["trip_distance", "fare_amount", "tip_amount", "total_amount"]
OUTPUT_PATH = Path("data/processed/taxi_clean.parquet")
POSITIVE_REQUIRED_COLUMNS = ["trip_distance", "total_amount", "duration_minutes"]
SKEWED_COLUMNS = ["trip_distance", "fare_amount", "tip_amount", "total_amount", "duration_minutes"]

PAYMENT_TYPE_MAP = {
	"1": "credit_card",
	"2": "cash",
	"3": "no_charge",
	"4": "dispute",
	"5": "unknown",
	"6": "voided_trip",
	"0": "unknown",
}

RATECODEID_MAP = {
	"1": "standard_rate",
	"2": "jfk",
	"3": "newark",
	"4": "nassau_or_westchester",
	"5": "negotiated_fare",
	"6": "group_ride",
	"99": "unknown",
	"0": "unknown",
}

PAYMENT_TYPE_CODE_MAP = {
	"unknown": 0.0,
	"credit_card": 1.0,
	"cash": 2.0,
	"no_charge": 3.0,
	"dispute": 4.0,
	"voided_trip": 6.0,
}

RATECODEID_CODE_MAP = {
	"unknown": 0.0,
	"standard_rate": 1.0,
	"jfk": 2.0,
	"newark": 3.0,
	"nassau_or_westchester": 4.0,
	"negotiated_fare": 5.0,
	"group_ride": 6.0,
}


@dataclass
class NumpyStandardScaler:
	mean_: np.ndarray
	scale_: np.ndarray

	def transform(self, values: np.ndarray) -> np.ndarray:
		return (values - self.mean_) / self.scale_


def _fill_numeric_missing(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
	for column in columns:
		if column not in df.columns:
			continue
		df[column] = pd.to_numeric(df[column], errors="coerce")
		median_value = df[column].median(skipna=True)
		if pd.isna(median_value):
			median_value = 0.0
		df[column] = df[column].fillna(float(median_value)).astype(float)
	return df


def _coerce_numeric_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
	for column in columns:
		if column in df.columns:
			df[column] = pd.to_numeric(df[column], errors="coerce")
	return df


def _remove_invalid_positive_rows(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
	valid_mask = pd.Series(True, index=df.index)
	for column in columns:
		if column not in df.columns:
			valid_mask &= False
			continue
		series = pd.to_numeric(df[column], errors="coerce")
		valid_mask &= series.notna() & (series > 0)
	return df.loc[valid_mask].copy()


def _clip_outliers_inplace(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
	for column in columns:
		if column not in df.columns:
			continue

		series = pd.to_numeric(df[column], errors="coerce")
		if series.dropna().empty:
			df[column] = 0.0
			continue

		lower = float(series.quantile(0.01))
		upper = float(series.quantile(0.99))
		if not np.isfinite(lower):
			lower = float(series.min(skipna=True))
		if not np.isfinite(upper):
			upper = float(series.max(skipna=True))
		if lower > upper:
			lower, upper = upper, lower

		clipped = series.clip(lower=lower, upper=upper)
		if clipped.isna().all():
			clipped = clipped.fillna(0.0)
		else:
			clipped = clipped.fillna(float(clipped.median(skipna=True)))

		df[column] = clipped.astype(float)

	return df


def _format_time(value: Any) -> str:
	if pd.isna(value):
		return "N/A"
	return pd.Timestamp(value).strftime("%Y-%m-%d %H:%M")


def _build_hover_label(row: pd.Series) -> str:
	return "\n".join(
		[
			f"Pickup: {_format_time(row.get('tpep_pickup_datetime'))}",
			f"Dropoff: {_format_time(row.get('tpep_dropoff_datetime'))}",
			f"Distance (mi): {row.get('trip_distance', np.nan):.2f}" if pd.notna(row.get("trip_distance")) else "Distance (mi): N/A",
			f"Fare ($): {row.get('fare_amount', np.nan):.2f}" if pd.notna(row.get("fare_amount")) else "Fare ($): N/A",
			f"Tip ($): {row.get('tip_amount', np.nan):.2f}" if pd.notna(row.get("tip_amount")) else "Tip ($): N/A",
			f"Total ($): {row.get('total_amount', np.nan):.2f}" if pd.notna(row.get("total_amount")) else "Total ($): N/A",
			f"Passengers: {row.get('passenger_count', 'N/A')}",
			f"PU Zone ID: {row.get('pulocationid', 'N/A')}",
			f"DO Zone ID: {row.get('dolocationid', 'N/A')}",
		]
	)


def _add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
	if "hour_of_day" in df.columns:
		hours = pd.to_numeric(df["hour_of_day"], errors="coerce").fillna(0.0).astype(float)
		radians = 2.0 * np.pi * (hours % 24.0) / 24.0
		df["hour_sin"] = np.sin(radians)
		df["hour_cos"] = np.cos(radians)

	if "day_of_week" in df.columns:
		days = pd.to_numeric(df["day_of_week"], errors="coerce").fillna(0.0).astype(float)
		radians = 2.0 * np.pi * (days % 7.0) / 7.0
		df["dow_sin"] = np.sin(radians)
		df["dow_cos"] = np.cos(radians)

	if "trip_distance" in df.columns and "duration_minutes" in df.columns:
		distance = pd.to_numeric(df["trip_distance"], errors="coerce").fillna(0.0).astype(float)
		duration_minutes = pd.to_numeric(df["duration_minutes"], errors="coerce").fillna(0.0).astype(float)
		duration_hours = np.maximum(duration_minutes / 60.0, 1e-3)
		speed = distance / duration_hours
		df["avg_speed_mph"] = pd.Series(speed, index=df.index).clip(lower=0.0, upper=80.0)

	if "tip_amount" in df.columns and "fare_amount" in df.columns:
		tip = pd.to_numeric(df["tip_amount"], errors="coerce").fillna(0.0).astype(float)
		fare = pd.to_numeric(df["fare_amount"], errors="coerce").fillna(0.0).astype(float)
		tip_rate = tip / np.maximum(fare, 1e-3)
		df["tip_rate"] = pd.Series(tip_rate, index=df.index).clip(lower=0.0, upper=2.0)

	return df


def _slugify_category(value: str) -> str:
	clean = "".join(ch.lower() if ch.isalnum() else "_" for ch in value.strip())
	while "__" in clean:
		clean = clean.replace("__", "_")
	clean = clean.strip("_")
	return clean or "unknown"


def _normalize_code_value(value: Any) -> str:
	if pd.isna(value):
		return "unknown"
	text = str(value).strip()
	if text.endswith(".0"):
		text = text[:-2]
	return text


def _normalize_categorical_codes(df: pd.DataFrame) -> pd.DataFrame:
	if "payment_type" in df.columns:
		codes = df["payment_type"].map(_normalize_code_value)
		df["payment_type"] = codes.map(lambda code: PAYMENT_TYPE_MAP.get(code, f"other_{code}"))
		df["payment_type_code"] = df["payment_type"].map(lambda label: PAYMENT_TYPE_CODE_MAP.get(str(label), -1.0)).astype(float)

	if "ratecodeid" in df.columns:
		codes = df["ratecodeid"].map(_normalize_code_value)
		df["ratecodeid"] = codes.map(lambda code: RATECODEID_MAP.get(code, f"other_{code}"))
		df["ratecodeid_code"] = df["ratecodeid"].map(lambda label: RATECODEID_CODE_MAP.get(str(label), -1.0)).astype(float)

	return df


def preprocess_rows(rows: list[dict[str, Any]], save_path: Path = OUTPUT_PATH) -> pd.DataFrame:
	df = pd.DataFrame(rows)
	if df.empty:
		save_path.parent.mkdir(parents=True, exist_ok=True)
		df.to_parquet(save_path, index=False)
		return df

	for column in DATETIME_COLUMNS:
		if column in df.columns:
			df[column] = pd.to_datetime(df[column], errors="coerce")

	if "tpep_pickup_datetime" in df.columns:
		df["hour_of_day"] = df["tpep_pickup_datetime"].dt.hour
		df["day_of_week"] = df["tpep_pickup_datetime"].dt.dayofweek
	else:
		df["hour_of_day"] = np.nan
		df["day_of_week"] = np.nan

	if "tpep_pickup_datetime" in df.columns and "tpep_dropoff_datetime" in df.columns:
		duration = df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]
		df["duration_minutes"] = duration.dt.total_seconds() / 60.0
		df.loc[df["duration_minutes"] < 0, "duration_minutes"] = np.nan
	else:
		df["duration_minutes"] = np.nan

	df = _coerce_numeric_columns(df, NUMERIC_COLUMNS + ["duration_minutes", "hour_of_day", "day_of_week"])
	df = _remove_invalid_positive_rows(df, POSITIVE_REQUIRED_COLUMNS)
	df = _clip_outliers_inplace(df, SKEWED_COLUMNS)

	df = _fill_numeric_missing(df, NUMERIC_COLUMNS)
	df = _fill_numeric_missing(df, ["duration_minutes", "hour_of_day", "day_of_week"])

	if "passenger_count" in df.columns:
		df["passenger_count"] = pd.to_numeric(df["passenger_count"], errors="coerce").fillna(0).astype(float)

	if "pulocationid" in df.columns:
		df["pulocationid"] = pd.to_numeric(df["pulocationid"], errors="coerce").fillna(-1).astype(int)

	if "dolocationid" in df.columns:
		df["dolocationid"] = pd.to_numeric(df["dolocationid"], errors="coerce").fillna(-1).astype(int)

	df = _normalize_categorical_codes(df)
	df = _add_engineered_features(df)
	df = _fill_numeric_missing(df, [
		"hour_sin",
		"hour_cos",
		"dow_sin",
		"dow_cos",
		"avg_speed_mph",
		"tip_rate",
		"payment_type_code",
		"ratecodeid_code",
	])

	df["hover_label"] = df.apply(_build_hover_label, axis=1)

	save_path.parent.mkdir(parents=True, exist_ok=True)
	df.to_parquet(save_path, index=False)
	return df


def get_available_features(df: pd.DataFrame) -> list[str]:
	excluded = {"hover_label", "pulocationid", "dolocationid"}
	numeric_features: list[str] = []
	for column in df.columns:
		if column in excluded:
			continue
		if pd.api.types.is_numeric_dtype(df[column]):
			numeric_features.append(column)
	return numeric_features


def build_feature_matrix(
	df: pd.DataFrame,
	selected_features: list[str],
	standardize: bool = True,
) -> tuple[np.ndarray, Any]:
	if not selected_features:
		raise ValueError("selected_features cannot be empty")

	missing = [column for column in selected_features if column not in df.columns]
	if missing:
		raise ValueError(f"Selected features not found in dataframe: {missing}")

	matrix = df[selected_features].apply(pd.to_numeric, errors="coerce")
	matrix = matrix.fillna(matrix.median(numeric_only=True)).fillna(0.0)
	x = matrix.to_numpy(dtype=float)

	if not standardize:
		return x, None

	mean = x.mean(axis=0)
	scale = x.std(axis=0)
	scale = np.where(scale == 0, 1.0, scale)
	scaler = NumpyStandardScaler(mean_=mean, scale_=scale)
	x_scaled = scaler.transform(x)
	return x_scaled, scaler

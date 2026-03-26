from pathlib import Path


DATASET_ID = "4b4i-vvec"
DOMAIN = "data.cityofnewyork.us"
BASE_URL = f"https://{DOMAIN}/resource/{DATASET_ID}.json"
DEFAULT_LIMIT = 10000


DATA_DIR = Path("data")
CACHE_DIR = DATA_DIR / "cache"
RAW_CACHE_PATH = CACHE_DIR / "raw_trips.json"
PROCESSED_CACHE_PATH = CACHE_DIR / "processed_trips.parquet"


DEFAULT_SELECT_COLUMNS = [
	"tpep_pickup_datetime",
	"tpep_dropoff_datetime",
	"passenger_count",
	"trip_distance",
	"fare_amount",
	"tip_amount",
	"total_amount",
	"payment_type",
	"ratecodeid",
	"pulocationid",
	"dolocationid",
]


def get_select_clause(cols: list[str]) -> str:
	return ",".join(cols)

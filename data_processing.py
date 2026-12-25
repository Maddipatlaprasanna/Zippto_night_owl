"""
Data cleaning, feature engineering, cost modeling, and KPI aggregation
for the Zippto Night Owl - Night Delivery Business Analysis dashboard.

All business definitions follow `questions.md`:
- Night: orders placed between 00:00 and 04:00 IST (hours 0, 1, 2, 3).
- Day: all other hours (04:00 to 23:59 IST).
- Since launch: orders placed on or after 2026-09-28 00:00:00 IST.
- Cleaned data: duplicates removed (exact + duplicate order_id preferring app),
  test orders removed, city names standardized, timestamps converted to IST.
- Refunds: separate negative GMV rows with status REFUNDED linked via order_id
  (stripping trailing '-R').
- Unit economics & costs loaded dynamically from cost_sheet.json and
  cost_rider_by_hour.csv.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

IST_TZ = "Asia/Kolkata"
LAUNCH_TIMESTAMP_IST = pd.Timestamp("2026-09-28 00:00:00", tz=IST_TZ)
LAUNCH_DATE = LAUNCH_TIMESTAMP_IST.date()

CITY_MAPPING: Dict[str, str] = {
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "blr": "Bengaluru",
    "gurugram": "Gurugram",
    "gurgaon": "Gurugram",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
}

CANONICAL_CITIES = ["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]


BASE_DIR = Path(__file__).resolve().parent

DATA_FILES = {
    "orders": "data/orders.csv",
    "customers": "data/customers.csv",
    "stores": "data/stores.csv",
    "riders": "data/riders.csv",
    "experiment": "data/experiment_assignment.csv",
    "rider_cost": "data/cost_rider_by_hour.csv",
    "cost_sheet": "data/cost_sheet.json",
}


def resolve_data_path(rel_path: str, custom_dir: Optional[Path] = None) -> Path:
    """Resolve a project-relative path (e.g. 'data/orders.csv') cleanly on any OS/cloud."""
    if custom_dir is not None:
        return Path(custom_dir) / Path(rel_path).name

    p_rel = Path(rel_path)
    if p_rel.exists():
        return p_rel

    p_base = BASE_DIR / p_rel
    if p_base.exists():
        return p_base

    raise FileNotFoundError(
        f"Required dataset file '{rel_path}' was not found. "
        "Ensure all CSV and JSON files are inside the 'data/' folder next to app.py."
    )


def resolve_data_dir(custom_dir: Optional[Path] = None) -> Path:
    """Locate the relative 'data/' folder for cloud and local deployments."""
    return resolve_data_path(DATA_FILES["orders"], custom_dir).parent


def standardize_city(series: pd.Series) -> pd.Series:
    """Trim, lowercase, and map raw city spellings to canonical city names."""
    cleaned = series.astype(str).str.strip().str.lower()
    mapped = cleaned.map(CITY_MAPPING)
    return mapped.fillna(series.astype(str).str.strip().str.title())


def parse_timestamps_to_ist(raw_ts: pd.Series) -> Tuple[pd.Series, pd.Series]:
    """
    Parse mixed UTC ('...Z') and local IST timestamps into tz-aware Asia/Kolkata.
    Returns (created_at_ist, is_utc_mask).
    """
    ts_str = raw_ts.astype(str).str.strip()
    is_utc = ts_str.str.endswith("Z")

    result = pd.Series(pd.NaT, index=raw_ts.index, dtype=f"datetime64[ns, {IST_TZ}]")

    if is_utc.any():
        result.loc[is_utc] = pd.to_datetime(
            ts_str.loc[is_utc], utc=True, errors="coerce"
        ).dt.tz_convert(IST_TZ)

    if (~is_utc).any():
        local_dt = pd.to_datetime(ts_str.loc[~is_utc], errors="coerce")
        result.loc[~is_utc] = local_dt.dt.tz_localize(
            IST_TZ, ambiguous="NaT", nonexistent="NaT"
        )

    return result, is_utc


@dataclass
class ZipptoDataset:
    orders_clean: pd.DataFrame
    delivered_orders: pd.DataFrame
    refunds: pd.DataFrame
    customers: pd.DataFrame
    stores: pd.DataFrame
    riders: pd.DataFrame
    experiment: pd.DataFrame
    rider_cost: pd.DataFrame
    cost_sheet: Dict[str, float]
    audit: Dict[str, object]
    data_dir: Path


def load_and_clean_data(data_dir: Optional[Path] = None) -> ZipptoDataset:
    """Load all raw files via relative paths (e.g. 'data/orders.csv'), clean, and enrich."""
    resolved_dir = resolve_data_dir(data_dir)

    orders_raw = pd.read_csv(resolve_data_path("data/orders.csv", data_dir))
    customers = pd.read_csv(resolve_data_path("data/customers.csv", data_dir))
    stores = pd.read_csv(resolve_data_path("data/stores.csv", data_dir))
    riders = pd.read_csv(resolve_data_path("data/riders.csv", data_dir))
    experiment = pd.read_csv(resolve_data_path("data/experiment_assignment.csv", data_dir))
    rider_cost = pd.read_csv(resolve_data_path("data/cost_rider_by_hour.csv", data_dir))
    with open(resolve_data_path("data/cost_sheet.json", data_dir), "r", encoding="utf-8") as f:
        cost_sheet = json.load(f)

    # Clean dimension tables
    customers = customers.drop_duplicates(subset="customer_id").copy()
    customers["city"] = standardize_city(customers["city"])
    customers["signup_date"] = pd.to_datetime(customers["signup_date"], errors="coerce")

    stores = stores.drop_duplicates(subset="store_id").copy()
    stores["city"] = standardize_city(stores["city"])
    stores["night_enabled"] = stores["night_enabled"].astype(bool)

    riders = riders.drop_duplicates(subset="rider_id").copy()
    riders["city"] = standardize_city(riders["city"])

    experiment = experiment.drop_duplicates(subset="customer_id").copy()
    experiment["experiment_group"] = experiment["experiment_group"].astype(str).str.strip().str.lower()
    experiment["assigned_at"] = pd.to_datetime(experiment["assigned_at"], errors="coerce")
    experiment = experiment.merge(
        customers[["customer_id", "city"]], on="customer_id", how="left"
    )

    rider_cost = rider_cost.drop_duplicates(subset="hour").copy()
    rider_cost["hour"] = rider_cost["hour"].astype(int)
    rider_cost["rider_cost_per_order"] = rider_cost["rider_cost_per_order"].astype(float)

    gross_margin = float(cost_sheet["gross_margin_on_goods"])
    packaging_cost = float(cost_sheet["packaging_cost_per_order"])
    night_store_cost = float(cost_sheet["night_store_cost_per_store_per_night_inr"])

    # Audit metrics on RAW orders
    raw_row_count = int(len(orders_raw))
    raw_utc_rows = int(orders_raw["created_at"].astype(str).str.strip().str.endswith("Z").sum())
    raw_city_variants = int(orders_raw["city"].nunique())
    raw_missing_delivered_minutes = int(orders_raw["delivered_minutes"].isna().sum())
    raw_missing_promo = int(orders_raw["promo_code"].isna().sum())

    # Step 1: Drop exact duplicates
    df = orders_raw.copy()
    df = df.drop_duplicates()
    exact_dupes_removed = raw_row_count - int(len(df))

    # Step 2: Standardize city spellings before deduplicating / aggregating
    df["city"] = standardize_city(df["city"])
    # Fill any unexpected missing city using store city
    store_city_map = stores.set_index("store_id")["city"]
    df["city"] = df["city"].fillna(df["store_id"].map(store_city_map))

    # Step 3: Parse timestamps to IST
    df["created_at_ist"], df["is_utc_raw"] = parse_timestamps_to_ist(df["created_at"])

    # Step 4: Deduplicate order_id preferring 'app' over 'legacy_pos'
    before_id_dedupe = int(len(df))
    priority_map = {"app": 1, "legacy_pos": 2}
    df["_source_priority"] = df["source_system"].astype(str).str.strip().str.lower().map(priority_map).fillna(9)
    df = (
        df.sort_values(["_source_priority", "created_at_ist"])
        .drop_duplicates(subset="order_id", keep="first")
        .drop(columns=["_source_priority"])
        .copy()
    )
    id_dupes_removed = before_id_dedupe - int(len(df))

    # Step 5: Handle numeric types and test orders
    for col in ["gmv", "discount", "delivery_fee", "promised_minutes", "delivered_minutes"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["discount"] = df["discount"].fillna(0.0)
    df["delivery_fee"] = df["delivery_fee"].fillna(0.0)
    df["status"] = df["status"].astype(str).str.strip().str.upper()
    df["is_test"] = df["is_test"].astype(bool)

    before_test = int(len(df))
    df = df[~df["is_test"]].copy()
    test_orders_removed = before_test - int(len(df))

    # Step 6: Temporal & operational features
    df["hour"] = df["created_at_ist"].dt.hour
    df["date"] = df["created_at_ist"].dt.date
    # Monday-start week string (matching IST calendar weeks)
    week_start = (
        df["created_at_ist"].dt.normalize()
        - pd.to_timedelta(df["created_at_ist"].dt.day_of_week, unit="D")
    )
    week_end = week_start + pd.Timedelta(days=6)
    df["week_start"] = week_start.dt.date
    df["week_label"] = (
        week_start.dt.strftime("%b %d") + " - " + week_end.dt.strftime("%b %d")
    )
    df["week_number"] = ((week_start - pd.Timestamp("2026-08-03", tz=IST_TZ)).dt.days // 7) + 1
    df["hour_band"] = np.where((df["hour"] >= 0) & (df["hour"] < 4), "Night", "Day")
    df["since_launch"] = df["created_at_ist"] >= LAUNCH_TIMESTAMP_IST

    # Step 7: Join experiment group & rider hourly cost & store night flag
    df = df.merge(
        experiment[["customer_id", "experiment_group"]],
        on="customer_id",
        how="left",
    )
    df["experiment_group"] = df["experiment_group"].fillna("unassigned")

    df = df.merge(rider_cost, on="hour", how="left")
    df = df.merge(
        stores[["store_id", "night_enabled"]],
        on="store_id",
        how="left",
    )
    df["night_enabled"] = df["night_enabled"].fillna(False).astype(bool)

    # Step 8: Link refund rows to original delivered orders
    refunds = df[df["status"] == "REFUNDED"].copy()
    refunds["original_order_id"] = refunds["order_id"].astype(str).str.replace(r"-R$", "", regex=True)

    delivered_lookup = df.loc[
        df["status"] == "DELIVERED",
        ["order_id", "created_at_ist", "date", "week_start", "week_label", "city", "hour", "hour_band", "since_launch", "experiment_group", "gmv"],
    ].rename(
        columns={
            "order_id": "original_order_id",
            "created_at_ist": "orig_created_at_ist",
            "date": "orig_date",
            "week_start": "orig_week_start",
            "week_label": "orig_week_label",
            "city": "orig_city",
            "hour": "orig_hour",
            "hour_band": "orig_hour_band",
            "since_launch": "orig_since_launch",
            "experiment_group": "orig_experiment_group",
            "gmv": "orig_gmv",
        }
    )

    refunds = refunds.merge(delivered_lookup, on="original_order_id", how="left")
    matched_refunds = int(refunds["orig_gmv"].notna().sum())
    unmatched_refunds = int(refunds["orig_gmv"].isna().sum())

    # Aggregate refunded amount per original delivered order
    refund_by_order = (
        refunds.groupby("original_order_id")["gmv"]
        .sum()
        .abs()
        .rename("refunded_gmv")
    )

    # Prepare enriched orders_clean (keep REFUNDED row linking columns too)
    orders_clean = df.merge(
        refund_by_order,
        left_on="order_id",
        right_index=True,
        how="left",
    )
    orders_clean["refunded_gmv"] = orders_clean["refunded_gmv"].fillna(0.0)
    orders_clean["is_refunded_order"] = orders_clean["refunded_gmv"] > 0

    # Unit economics on DELIVERED orders
    delivered_orders = orders_clean[orders_clean["status"] == "DELIVERED"].copy()
    delivered_orders["on_time"] = (
        delivered_orders["delivered_minutes"] <= delivered_orders["promised_minutes"]
    )
    delivered_orders["delay_minutes"] = (
        delivered_orders["delivered_minutes"] - delivered_orders["promised_minutes"]
    )
    delivered_orders["net_revenue"] = (
        (delivered_orders["gmv"] - delivered_orders["discount"]) * gross_margin
        + delivered_orders["delivery_fee"]
    )
    delivered_orders["packaging_cost"] = packaging_cost
    delivered_orders["variable_contribution"] = (
        delivered_orders["net_revenue"]
        - delivered_orders["rider_cost_per_order"]
        - delivered_orders["packaging_cost"]
    )
    delivered_orders["net_gmv"] = delivered_orders["gmv"] - delivered_orders["refunded_gmv"]

    # Operating date bounds (based on actual delivered orders: 16 full weeks, 56 launch nights)
    min_date = delivered_orders["date"].min()
    max_date = delivered_orders["date"].max()

    audit = {
        "raw_rows": raw_row_count,
        "raw_utc_rows": raw_utc_rows,
        "raw_city_variants": raw_city_variants,
        "clean_city_count": int(orders_clean["city"].nunique()),
        "exact_duplicates_removed": exact_dupes_removed,
        "order_id_duplicates_removed": id_dupes_removed,
        "total_duplicates_removed": exact_dupes_removed + id_dupes_removed,
        "test_orders_removed": test_orders_removed,
        "clean_total_rows": int(len(orders_clean)),
        "delivered_orders": int(len(delivered_orders)),
        "refund_records": int(len(refunds)),
        "matched_refunds": matched_refunds,
        "unmatched_refunds": unmatched_refunds,
        "cancelled_orders": int((orders_clean["status"] == "CANCELLED").sum()),
        "total_customers": int(customers["customer_id"].nunique()),
        "total_stores": int(stores["store_id"].nunique()),
        "night_enabled_stores": int(stores["night_enabled"].sum()),
        "total_riders": int(riders["rider_id"].nunique()),
        "raw_missing_delivered_minutes": raw_missing_delivered_minutes,
        "raw_missing_promo_codes": raw_missing_promo,
        "min_date": min_date,
        "max_date": max_date,
        "launch_date": LAUNCH_DATE,
        "night_store_cost_per_night": night_store_cost,
        "launch_nights_count": int((max_date - LAUNCH_DATE).days + 1) if max_date >= LAUNCH_DATE else 0,
    }

    return ZipptoDataset(
        orders_clean=orders_clean,
        delivered_orders=delivered_orders,
        refunds=refunds,
        customers=customers,
        stores=stores,
        riders=riders,
        experiment=experiment,
        rider_cost=rider_cost,
        cost_sheet=cost_sheet,
        audit=audit,
        data_dir=resolved_dir,
    )


def filter_orders(
    df: pd.DataFrame,
    cities: Optional[Iterable[str]] = None,
    date_range: Optional[Tuple[object, object]] = None,
    hour_bands: Optional[Iterable[str]] = None,
    statuses: Optional[Iterable[str]] = None,
    experiment_groups: Optional[Iterable[str]] = None,
    since_launch_only: bool = False,
) -> pd.DataFrame:
    """Apply common dashboard sidebar filters safely to an order DataFrame."""
    out = df
    if since_launch_only and "since_launch" in out.columns:
        out = out[out["since_launch"]]
    if cities is not None:
        city_list = list(cities)
        out = out[out["city"].isin(city_list)]
    if date_range is not None and len(date_range) == 2:
        start_d, end_d = date_range
        out = out[(out["date"] >= start_d) & (out["date"] <= end_d)]
    if hour_bands is not None and "hour_band" in out.columns:
        band_list = list(hour_bands)
        out = out[out["hour_band"].isin(band_list)]
    if statuses is not None and "status" in out.columns:
        status_list = list(statuses)
        out = out[out["status"].isin(status_list)]
    if experiment_groups is not None and "experiment_group" in out.columns:
        grp_list = list(experiment_groups)
        out = out[out["experiment_group"].isin(grp_list)]
    return out


def compute_night_store_cost(
    stores: pd.DataFrame,
    cost_sheet: Dict[str, float],
    cities: Iterable[str],
    start_date,
    end_date,
) -> Tuple[float, Dict[str, float], int]:
    """
    Calculate fixed night store cost (including zero-order store-nights)
    for night-enabled stores across calendar nights >= LAUNCH_DATE within [start_date, end_date].
    Returns (total_cost, cost_by_city_dict, num_nights).
    """
    eff_start = max(start_date, LAUNCH_DATE)
    eff_end = end_date
    if eff_end < eff_start:
        return 0.0, {c: 0.0 for c in cities}, 0

    num_nights = int((eff_end - eff_start).days + 1)
    rate = float(cost_sheet["night_store_cost_per_store_per_night_inr"])
    night_stores = stores[(stores["night_enabled"]) & (stores["city"].isin(list(cities)))]
    counts = night_stores.groupby("city")["store_id"].nunique()
    cost_by_city = {c: float(counts.get(c, 0) * num_nights * rate) for c in cities}
    total_cost = sum(cost_by_city.values())
    return total_cost, cost_by_city, num_nights


def compute_overview_metrics(
    delivered_df: pd.DataFrame,
    all_orders_df: pd.DataFrame,
) -> Dict[str, object]:
    """KPIs and aggregated charts for Page 1: Business Overview."""
    total_delivered = int(len(delivered_df))
    gross_gmv = float(delivered_df["gmv"].sum()) if total_delivered else 0.0
    total_refunded = float(delivered_df["refunded_gmv"].sum()) if total_delivered else 0.0
    net_gmv = float(delivered_df["net_gmv"].sum()) if total_delivered else 0.0
    aov = gross_gmv / total_delivered if total_delivered else 0.0
    total_customers = int(delivered_df["customer_id"].nunique()) if total_delivered else 0
    night_orders = int((delivered_df["hour_band"] == "Night").sum()) if total_delivered else 0
    night_pct = (night_orders / total_delivered * 100.0) if total_delivered else 0.0

    # City-wise distribution (delivered)
    if total_delivered:
        city_summary = (
            delivered_df.groupby("city", as_index=False)
            .agg(
                delivered_orders=("order_id", "count"),
                gross_gmv=("gmv", "sum"),
                refunded_gmv=("refunded_gmv", "sum"),
                net_gmv=("net_gmv", "sum"),
                night_orders=("hour_band", lambda s: int((s == "Night").sum())),
                customers=("customer_id", "nunique"),
            )
            .sort_values("net_gmv", ascending=False)
        )
        city_summary["aov"] = np.where(
            city_summary["delivered_orders"] > 0,
            city_summary["gross_gmv"] / city_summary["delivered_orders"],
            0.0,
        )
        city_summary["night_share_pct"] = np.where(
            city_summary["delivered_orders"] > 0,
            city_summary["night_orders"] / city_summary["delivered_orders"] * 100.0,
            0.0,
        )
        city_summary["rank"] = range(1, len(city_summary) + 1)
    else:
        city_summary = pd.DataFrame(
            columns=["city", "delivered_orders", "gross_gmv", "refunded_gmv", "net_gmv", "night_orders", "customers", "aov", "night_share_pct", "rank"]
        )

    # Order status distribution (from filtered all_orders_df)
    if len(all_orders_df):
        status_dist = (
            all_orders_df.groupby("status", as_index=False)
            .agg(count=("order_id", "count"))
            .sort_values("count", ascending=False)
        )
        status_dist["pct"] = status_dist["count"] / status_dist["count"].sum() * 100.0
    else:
        status_dist = pd.DataFrame(columns=["status", "count", "pct"])

    # Daily trend (delivered)
    if total_delivered:
        daily_trend = (
            delivered_df.groupby(["date", "hour_band"], as_index=False)
            .agg(orders=("order_id", "count"), gmv=("gmv", "sum"), net_gmv=("net_gmv", "sum"))
            .sort_values("date")
        )
        weekly_trend = (
            delivered_df.groupby(["week_start", "week_label", "hour_band"], as_index=False)
            .agg(orders=("order_id", "count"), gmv=("gmv", "sum"), net_gmv=("net_gmv", "sum"))
            .sort_values("week_start")
        )
    else:
        daily_trend = pd.DataFrame(columns=["date", "hour_band", "orders", "gmv", "net_gmv"])
        weekly_trend = pd.DataFrame(columns=["week_start", "week_label", "hour_band", "orders", "gmv", "net_gmv"])

    return {
        "total_delivered": total_delivered,
        "gross_gmv": gross_gmv,
        "total_refunded": total_refunded,
        "net_gmv": net_gmv,
        "aov": aov,
        "total_customers": total_customers,
        "night_orders": night_orders,
        "night_pct": night_pct,
        "city_summary": city_summary,
        "status_dist": status_dist,
        "daily_trend": daily_trend,
        "weekly_trend": weekly_trend,
    }


def compute_operations_metrics(
    delivered_df: pd.DataFrame,
    stores: pd.DataFrame,
    cost_sheet: Dict[str, float],
    cities: Iterable[str],
    start_date,
    end_date,
) -> Dict[str, object]:
    """KPIs and breakdowns for Page 2: Night Operations & Profitability."""
    city_list = list(cities)
    total_store_cost, store_cost_by_city, num_nights = compute_night_store_cost(
        stores, cost_sheet, city_list, start_date, end_date
    )

    night_df = delivered_df[delivered_df["hour_band"] == "Night"]
    day_df = delivered_df[delivered_df["hour_band"] == "Day"]

    n_night = int(len(night_df))
    n_day = int(len(day_df))

    night_gmv = float(night_df["gmv"].sum()) if n_night else 0.0
    day_gmv = float(day_df["gmv"].sum()) if n_day else 0.0
    night_aov = night_gmv / n_night if n_night else 0.0
    day_aov = day_gmv / n_day if n_day else 0.0

    night_ontime = float(night_df["on_time"].mean() * 100.0) if n_night else 0.0
    day_ontime = float(day_df["on_time"].mean() * 100.0) if n_day else 0.0

    night_avg_del = float(night_df["delivered_minutes"].mean()) if n_night else 0.0
    day_avg_del = float(day_df["delivered_minutes"].mean()) if n_day else 0.0

    night_var_contrib = float(night_df["variable_contribution"].sum()) if n_night else 0.0
    day_var_contrib = float(day_df["variable_contribution"].sum()) if n_day else 0.0

    night_total_contrib = night_var_contrib - total_store_cost
    night_cm_per_order = (night_total_contrib / n_night) if n_night else None
    night_var_cm_per_order = (night_var_contrib / n_night) if n_night else None
    day_cm_per_order = (day_var_contrib / n_day) if n_day else None

    # Night repeat rate
    if n_night:
        cust_counts = night_df.groupby("customer_id")["order_id"].nunique()
        night_customers = int(len(cust_counts))
        repeat_customers = int((cust_counts >= 2).sum())
        night_repeat_rate = repeat_customers / night_customers * 100.0 if night_customers else 0.0
    else:
        night_customers = 0
        repeat_customers = 0
        night_repeat_rate = 0.0

    # Refund rates (linked to original delivered orders)
    night_refunded = float(night_df["refunded_gmv"].sum()) if n_night else 0.0
    day_refunded = float(day_df["refunded_gmv"].sum()) if n_day else 0.0
    night_refund_rate = (night_refunded / night_gmv * 100.0) if night_gmv > 0 else 0.0
    day_refund_rate = (day_refunded / day_gmv * 100.0) if day_gmv > 0 else 0.0

    # City-wise night profitability
    rows = []
    for city in city_list:
        c_night = night_df[night_df["city"] == city]
        c_orders = int(len(c_night))
        c_var = float(c_night["variable_contribution"].sum()) if c_orders else 0.0
        c_store = float(store_cost_by_city.get(city, 0.0))
        c_total = c_var - c_store
        c_cm_order = (c_total / c_orders) if c_orders > 0 else None
        c_gmv = float(c_night["gmv"].sum()) if c_orders else 0.0
        c_ref = float(c_night["refunded_gmv"].sum()) if c_orders else 0.0
        c_ontime = float(c_night["on_time"].mean() * 100.0) if c_orders else 0.0
        rows.append(
            {
                "city": city,
                "night_orders": c_orders,
                "night_gmv": c_gmv,
                "variable_contribution": c_var,
                "fixed_store_cost": c_store,
                "total_contribution": c_total,
                "margin_per_order": c_cm_order,
                "on_time_pct": c_ontime,
                "refund_rate_pct": (c_ref / c_gmv * 100.0) if c_gmv > 0 else 0.0,
            }
        )
    city_night_df = pd.DataFrame(rows).sort_values(
        "margin_per_order", ascending=True, na_position="last"
    )

    # Hourly performance (0-23)
    if len(delivered_df):
        hourly_df = (
            delivered_df.groupby(["hour", "hour_band"], as_index=False)
            .agg(
                orders=("order_id", "count"),
                gmv=("gmv", "sum"),
                aov=("gmv", "mean"),
                on_time_pct=("on_time", lambda s: float(s.mean() * 100.0)),
                avg_delivered_min=("delivered_minutes", "mean"),
                avg_promised_min=("promised_minutes", "mean"),
                avg_rider_cost=("rider_cost_per_order", "mean"),
                avg_var_contrib=("variable_contribution", "mean"),
            )
            .sort_values("hour")
        )
    else:
        hourly_df = pd.DataFrame(
            columns=[
                "hour", "hour_band", "orders", "gmv", "aov",
                "on_time_pct", "avg_delivered_min", "avg_promised_min",
                "avg_rider_cost", "avg_var_contrib",
            ]
        )

    # Unit economics waterfall breakdown per night order (average)
    if n_night:
        night_unit_econ = {
            "avg_gmv": float(night_df["gmv"].mean()),
            "avg_discount": float(night_df["discount"].mean()),
            "avg_delivery_fee": float(night_df["delivery_fee"].mean()),
            "avg_net_revenue": float(night_df["net_revenue"].mean()),
            "avg_rider_cost": float(night_df["rider_cost_per_order"].mean()),
            "avg_packaging_cost": float(night_df["packaging_cost"].mean()),
            "avg_fixed_store_cost": float(total_store_cost / n_night),
            "avg_net_contribution": float(night_cm_per_order),
        }
    else:
        night_unit_econ = {}

    return {
        "n_night": n_night,
        "n_day": n_day,
        "night_gmv": night_gmv,
        "day_gmv": day_gmv,
        "night_aov": night_aov,
        "day_aov": day_aov,
        "night_ontime": night_ontime,
        "day_ontime": day_ontime,
        "night_avg_del": night_avg_del,
        "day_avg_del": day_avg_del,
        "night_var_contrib": night_var_contrib,
        "day_var_contrib": day_var_contrib,
        "total_night_store_cost": total_store_cost,
        "num_launch_nights": num_nights,
        "night_total_contrib": night_total_contrib,
        "night_cm_per_order": night_cm_per_order,
        "night_var_cm_per_order": night_var_cm_per_order,
        "day_cm_per_order": day_cm_per_order,
        "night_customers": night_customers,
        "repeat_customers": repeat_customers,
        "night_repeat_rate": night_repeat_rate,
        "night_refunded_gmv": night_refunded,
        "day_refunded_gmv": day_refunded,
        "night_refund_rate": night_refund_rate,
        "day_refund_rate": day_refund_rate,
        "city_night_df": city_night_df,
        "hourly_df": hourly_df,
        "night_unit_econ": night_unit_econ,
    }


def _normal_two_sided_pvalue(z_stat: float) -> float:
    """Two-sided p-value using complementary error function (exact normal approx)."""
    import math

    return float(math.erfc(abs(z_stat) / math.sqrt(2.0)))


def compute_experiment_metrics(
    delivered_df: pd.DataFrame,
    experiment_df: pd.DataFrame,
    cities: Iterable[str],
    start_date,
    end_date,
    experiment_groups: Iterable[str],
) -> Dict[str, object]:
    """KPIs, statistical test, and weekly breakdown for Page 3: Free Delivery Experiment."""
    city_list = list(cities)
    grp_list = list(experiment_groups)

    # Assigned users filtered by city and selected experiment groups
    assigned = experiment_df[
        (experiment_df["city"].isin(city_list))
        & (experiment_df["experiment_group"].isin(grp_list))
    ][["customer_id", "experiment_group", "city"]].drop_duplicates("customer_id")

    # Night delivered orders since launch within date range, cities, and groups
    exp_orders = delivered_df[
        (delivered_df["since_launch"])
        & (delivered_df["hour_band"] == "Night")
        & (delivered_df["city"].isin(city_list))
        & (delivered_df["date"] >= start_date)
        & (delivered_df["date"] <= end_date)
        & (delivered_df["experiment_group"].isin(grp_list))
    ].copy()

    order_counts = (
        exp_orders.groupby("customer_id")["order_id"]
        .nunique()
        .rename("night_orders")
    )
    user_metrics = assigned.merge(order_counts, on="customer_id", how="left")
    user_metrics["night_orders"] = user_metrics["night_orders"].fillna(0).astype(int)
    user_metrics["converted"] = user_metrics["night_orders"] >= 1

    # Aggregate by group
    group_summary = (
        user_metrics.groupby("experiment_group", as_index=False)
        .agg(
            assigned_users=("customer_id", "nunique"),
            converted_users=("converted", "sum"),
            total_night_orders=("night_orders", "sum"),
            night_orders_per_user=("night_orders", "mean"),
            conversion_rate_pct=("converted", lambda s: float(s.mean() * 100.0)),
        )
    )

    if len(exp_orders):
        order_econ = (
            exp_orders.groupby("experiment_group", as_index=False)
            .agg(
                avg_aov=("gmv", "mean"),
                avg_delivery_fee=("delivery_fee", "mean"),
                avg_discount=("discount", "mean"),
                avg_var_contribution=("variable_contribution", "mean"),
                total_var_contribution=("variable_contribution", "sum"),
                total_gmv=("gmv", "sum"),
                on_time_pct=("on_time", lambda s: float(s.mean() * 100.0)),
            )
        )
        group_summary = group_summary.merge(order_econ, on="experiment_group", how="left")
    else:
        for col in [
            "avg_aov", "avg_delivery_fee", "avg_discount",
            "avg_var_contribution", "total_var_contribution", "total_gmv", "on_time_pct",
        ]:
            group_summary[col] = np.nan

    # Lift & Welch t-test (when both groups are present)
    lift_pct: Optional[float] = None
    conv_lift_pp: Optional[float] = None
    diff_opu: Optional[float] = None
    t_stat: Optional[float] = None
    p_value: Optional[float] = None
    ci_low: Optional[float] = None
    ci_high: Optional[float] = None

    has_both = {"free_delivery", "control"}.issubset(set(group_summary["experiment_group"]))
    if has_both:
        gs = group_summary.set_index("experiment_group")
        free_opu = float(gs.loc["free_delivery", "night_orders_per_user"])
        ctrl_opu = float(gs.loc["control", "night_orders_per_user"])
        diff_opu = free_opu - ctrl_opu
        lift_pct = (diff_opu / ctrl_opu * 100.0) if ctrl_opu > 0 else None
        conv_lift_pp = float(
            gs.loc["free_delivery", "conversion_rate_pct"] - gs.loc["control", "conversion_rate_pct"]
        )

        x_free = user_metrics.loc[user_metrics["experiment_group"] == "free_delivery", "night_orders"].to_numpy(dtype=float)
        x_ctrl = user_metrics.loc[user_metrics["experiment_group"] == "control", "night_orders"].to_numpy(dtype=float)
        if len(x_free) > 1 and len(x_ctrl) > 1:
            se = float(np.sqrt(x_free.var(ddof=1) / len(x_free) + x_ctrl.var(ddof=1) / len(x_ctrl)))
            if se > 0:
                t_stat = diff_opu / se
                p_value = _normal_two_sided_pvalue(t_stat)
                ci_low = diff_opu - 1.959964 * se
                ci_high = diff_opu + 1.959964 * se

    # Weekly experiment trend
    users_by_group = assigned.groupby("experiment_group")["customer_id"].nunique()
    if len(exp_orders):
        weekly = (
            exp_orders.groupby(["week_start", "week_label", "experiment_group"], as_index=False)
            .agg(
                night_orders=("order_id", "nunique"),
                avg_var_contribution=("variable_contribution", "mean"),
                total_var_contribution=("variable_contribution", "sum"),
                total_gmv=("gmv", "sum"),
                avg_delivery_fee=("delivery_fee", "mean"),
            )
            .sort_values(["week_start", "experiment_group"])
        )
        weekly["assigned_users"] = weekly["experiment_group"].map(users_by_group)
        weekly["orders_per_user"] = weekly["night_orders"] / weekly["assigned_users"]

        # Compute weekly lift pivot if both groups present
        piv = weekly.pivot(index=["week_start", "week_label"], columns="experiment_group", values="orders_per_user").reset_index()
        if {"free_delivery", "control"}.issubset(piv.columns):
            piv["weekly_lift_pct"] = np.where(
                piv["control"] > 0,
                (piv["free_delivery"] - piv["control"]) / piv["control"] * 100.0,
                np.nan,
            )
            weekly_lift = piv[["week_start", "week_label", "free_delivery", "control", "weekly_lift_pct"]].sort_values("week_start")
        else:
            weekly_lift = pd.DataFrame()
    else:
        weekly = pd.DataFrame(
            columns=["week_start", "week_label", "experiment_group", "night_orders", "assigned_users", "orders_per_user", "avg_var_contribution"]
        )
        weekly_lift = pd.DataFrame()

    # City-level experiment comparison
    users_by_city_grp = (
        assigned.groupby(["city", "experiment_group"])["customer_id"]
        .nunique()
        .reset_index(name="assigned_users")
    )
    if len(exp_orders):
        orders_by_city_grp = (
            exp_orders.groupby(["city", "experiment_group"], as_index=False)
            .agg(
                night_orders=("order_id", "nunique"),
                avg_var_contribution=("variable_contribution", "mean"),
            )
        )
        city_exp = users_by_city_grp.merge(orders_by_city_grp, on=["city", "experiment_group"], how="left")
        city_exp["night_orders"] = city_exp["night_orders"].fillna(0).astype(int)
        city_exp["orders_per_user"] = np.where(
            city_exp["assigned_users"] > 0,
            city_exp["night_orders"] / city_exp["assigned_users"],
            0.0,
        )
    else:
        city_exp = users_by_city_grp.copy()
        city_exp["night_orders"] = 0
        city_exp["avg_var_contribution"] = np.nan
        city_exp["orders_per_user"] = 0.0

    # Randomization balance check across cities
    balance_ct = pd.crosstab(assigned["city"], assigned["experiment_group"], normalize="columns") * 100.0 if len(assigned) else pd.DataFrame()

    return {
        "group_summary": group_summary,
        "weekly": weekly,
        "weekly_lift": weekly_lift,
        "city_exp": city_exp,
        "balance_ct": balance_ct,
        "lift_pct": lift_pct,
        "conv_lift_pp": conv_lift_pp,
        "diff_opu": diff_opu,
        "t_stat": t_stat,
        "p_value": p_value,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "total_assigned": int(len(assigned)),
        "total_exp_night_orders": int(len(exp_orders)),
    }


def verify_all_questions(ds: ZipptoDataset) -> Dict[str, object]:
    """Print & return exact verification answers for the 12 questions in questions.md."""
    d_all = ds.delivered_orders
    d_launch = d_all[d_all["since_launch"]]
    all_cities = sorted(ds.orders_clean["city"].dropna().unique().tolist())
    max_d = ds.audit["max_date"]

    ov_launch = compute_overview_metrics(d_launch, ds.orders_clean[ds.orders_clean["since_launch"]])
    ops = compute_operations_metrics(
        d_launch, ds.stores, ds.cost_sheet, all_cities, LAUNCH_DATE, max_d
    )
    exp = compute_experiment_metrics(
        d_all, ds.experiment, all_cities, LAUNCH_DATE, max_d, ["free_delivery", "control"]
    )

    return {
        "Q1_delivered_orders_all_16w": len(d_all),
        "Q2_net_gmv_by_city_since_launch": ov_launch["city_summary"][["rank", "city", "net_gmv", "gross_gmv", "refunded_gmv"]].to_dict("records"),
        "Q3_night_order_share_pct": round(ov_launch["night_pct"], 2),
        "Q4_night_aov": round(ops["night_aov"], 2),
        "Q4_day_aov": round(ops["day_aov"], 2),
        "Q5_night_ontime_pct": round(ops["night_ontime"], 2),
        "Q5_day_ontime_pct": round(ops["day_ontime"], 2),
        "Q6_night_cm_per_order": round(ops["night_cm_per_order"], 2),
        "Q6_day_cm_per_order": round(ops["day_cm_per_order"], 2),
        "Q7_city_night_margin": ops["city_night_df"][["city", "night_orders", "variable_contribution", "fixed_store_cost", "total_contribution", "margin_per_order"]].to_dict("records"),
        "Q8_night_repeat_rate_pct": round(ops["night_repeat_rate"], 2),
        "Q9_night_refund_rate_pct": round(ops["night_refund_rate"], 2),
        "Q9_day_refund_rate_pct": round(ops["day_refund_rate"], 2),
        "Q10_total_duplicates_removed": ds.audit["total_duplicates_removed"],
        "Q11_raw_utc_rows": ds.audit["raw_utc_rows"],
        "Q12_experiment_groups": exp["group_summary"][["experiment_group", "assigned_users", "total_night_orders", "night_orders_per_user", "conversion_rate_pct", "avg_var_contribution"]].to_dict("records"),
        "Q12_lift_pct": round(exp["lift_pct"], 2) if exp["lift_pct"] is not None else None,
        "Q12_welch_t": round(exp["t_stat"], 4) if exp["t_stat"] is not None else None,
        "Q12_p_value": exp["p_value"],
        "Q12_ci_95": (round(exp["ci_low"], 4), round(exp["ci_high"], 4)),
    }


if __name__ == "__main__":
    dataset = load_and_clean_data()
    print("=== DATA QUALITY AUDIT ===")
    for k, v in dataset.audit.items():
        print(f"{k}: {v}")
    print("\n=== 12 BUSINESS QUESTIONS VERIFICATION ===")
    answers = verify_all_questions(dataset)
    print(json.dumps(answers, indent=2, default=str))

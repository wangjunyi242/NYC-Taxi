from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.preprocess import build_feature_matrix, get_available_features, preprocess_rows
from src.soda_client import fetch_rows
from src.state import init_state
from src.train import train_autoencoder

WORKLOG_PATH = Path("WORKLOG.md")
FETCH_LIMIT = 10000
DRAW_BUTTONS = ["drawline", "drawopenpath", "drawclosedpath", "drawcircle", "drawrect", "eraseshape"]
DEFAULT_FEATURE_PRIORITY = [
    "trip_distance",
    "duration_minutes",
    "avg_speed_mph",
    "fare_amount",
    "tip_amount",
    "tip_rate",
    "total_amount",
    "passenger_count",
    "payment_type_code",
    "ratecodeid_code",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]
SAFE_ABLATION_FEATURES = [
    "trip_distance",
    "duration_minutes",
    "fare_amount",
    "tip_amount",
    "total_amount",
    "passenger_count",
]
ABLATION_CONFIGS = [
    ("Adam + ReLU", "Adam", "ReLU"),
    ("Adam + GELU", "Adam", "GELU"),
    ("Adam + LeakyReLU", "Adam", "LeakyReLU"),
    ("AdamW + ReLU", "AdamW", "ReLU"),
    ("AdamW + GELU", "AdamW", "GELU"),
    ("AdamW + LeakyReLU", "AdamW", "LeakyReLU"),
]


@st.cache_data(show_spinner=False)
def cached_fetch_and_preprocess(where_filter: str | None, force_refresh: bool) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    rows = fetch_rows(limit=FETCH_LIMIT, where=where_filter, force=force_refresh)
    df_clean = preprocess_rows(rows)
    return rows, df_clean


def parse_hidden_sizes(text: str) -> list[int]:
    parts = [part.strip() for part in text.split(",") if part.strip()]
    if not parts:
        raise ValueError("Hidden sizes cannot be empty")
    hidden_sizes = [int(part) for part in parts]
    if any(value <= 0 for value in hidden_sizes):
        raise ValueError("Hidden sizes must be positive integers")
    return hidden_sizes


def append_worklog(features: list[str], hyperparams: dict[str, Any], history: dict[str, list[float]]) -> None:
    timestamp = datetime.now().isoformat(timespec="seconds")
    final_train_loss = history["train_loss"][-1] if history.get("train_loss") else None
    final_val_loss = history["val_loss"][-1] if history.get("val_loss") else None
    line = (
        f"- {timestamp} | features={features} | "
        f"hyperparams={json.dumps(hyperparams, ensure_ascii=False)} | "
        f"final_train_loss={final_train_loss} | final_val_loss={final_val_loss}\n"
    )
    WORKLOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with WORKLOG_PATH.open("a", encoding="utf-8") as file:
        file.write(line)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.25rem; padding-bottom: 2.5rem;}
        section[data-testid="stSidebar"] .block-container {padding-top: 1rem;}
        .card-title {font-size: 1.05rem; font-weight: 650; margin-bottom: 0.35rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def sanitize_latent(z: np.ndarray) -> tuple[np.ndarray, int]:
    z_array = np.asarray(z, dtype=float)
    if z_array.ndim != 2 or z_array.shape[1] < 2:
        raise ValueError("Latent embedding must be 2D with at least 2 columns")

    z2 = z_array[:, :2].copy()
    invalid_mask = ~np.isfinite(z2)
    invalid_count = int(invalid_mask.sum())

    if invalid_count > 0:
        for column_idx in range(2):
            col = z2[:, column_idx]
            finite_col = col[np.isfinite(col)]
            fill_value = float(np.median(finite_col)) if finite_col.size > 0 else 0.0
            col[~np.isfinite(col)] = fill_value
            z2[:, column_idx] = col

    return z2, invalid_count


def transform_heavy_tails(x_raw: np.ndarray, selected_features: list[str], enabled: bool) -> np.ndarray:
    if not enabled:
        return x_raw

    transformed = np.asarray(x_raw, dtype=float).copy()
    heavy_tail_cols = {"trip_distance", "duration_minutes", "fare_amount", "tip_amount", "total_amount"}

    for idx, feature in enumerate(selected_features):
        if feature in heavy_tail_cols:
            col = transformed[:, idx]
            col = np.clip(col, a_min=0.0, a_max=None)
            transformed[:, idx] = np.log1p(col)

    return transformed


def run_ablation_suite(df: pd.DataFrame, seed: int = 42) -> tuple[list[dict[str, Any]], list[str]]:
    features = [column for column in SAFE_ABLATION_FEATURES if column in df.columns]
    if len(features) < 2:
        raise ValueError("Need at least 2 SAFE numeric features for ablation")

    x_raw, _ = build_feature_matrix(df, features, standardize=False)
    results: list[dict[str, Any]] = []

    for label, optimizer_name, nonlinearity in ABLATION_CONFIGS:
        hp = {
            "epochs": 10,
            "batch_size": 256,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "hidden_sizes": [128, 64],
            "dropout": 0.0,
            "seed": int(seed),
            "input_noise_factor": 0.0,
            "orthogonalize_latent_space": False,
            "orthogonalization_weight": 0.0,
            "optimizer": optimizer_name,
            "nonlinearity": nonlinearity,
            "bottleneck_dim": 2,
        }
        _, history, latent_z, _ = train_autoencoder(
            x_raw,
            hyperparams=hp,
            standardize=True,
            progress_callback=None,
        )
        z_plot, _ = sanitize_latent(latent_z)
        assert z_plot.shape[0] == x_raw.shape[0], "Ablation Z must align with full X rows"

        results.append(
            {
                "label": label,
                "optimizer": optimizer_name,
                "nonlinearity": nonlinearity,
                "train_loss": float(history["train_loss"][-1]),
                "val_loss": float(history["val_loss"][-1]),
                "z_var_1": float(np.var(z_plot[:, 0])),
                "z_var_2": float(np.var(z_plot[:, 1])),
                "z": z_plot,
            }
        )

    return results, features


def stratified_sample_df(df: pd.DataFrame, by_col: str | None, max_points: int, seed: int = 42) -> pd.DataFrame:
    if len(df) <= max_points:
        return df

    if by_col is None or by_col not in df.columns:
        return df.sample(n=max_points, random_state=seed)

    grouped = {name: part for name, part in df.groupby(df[by_col].fillna("N/A").astype(str), dropna=False)}
    if not grouped:
        return df.sample(n=max_points, random_state=seed)

    sizes = {name: len(part) for name, part in grouped.items()}
    total = sum(sizes.values())
    quotas = {name: min(size, max(1, int(round((size / total) * max_points)))) for name, size in sizes.items()}

    assigned = sum(quotas.values())
    ordered = sorted(sizes, key=lambda name: sizes[name], reverse=True)

    while assigned > max_points:
        updated = False
        for name in ordered:
            if assigned <= max_points:
                break
            if quotas[name] > 1:
                quotas[name] -= 1
                assigned -= 1
                updated = True
        if not updated:
            break

    while assigned < max_points:
        updated = False
        for name in ordered:
            if assigned >= max_points:
                break
            if quotas[name] < sizes[name]:
                quotas[name] += 1
                assigned += 1
                updated = True
        if not updated:
            break

    sampled_parts: list[pd.DataFrame] = []
    for idx, name in enumerate(ordered):
        n_take = quotas.get(name, 0)
        if n_take <= 0:
            continue
        sampled_parts.append(grouped[name].sample(n=n_take, random_state=seed + idx))

    if not sampled_parts:
        return df.sample(n=max_points, random_state=seed)

    sampled = pd.concat(sampled_parts, axis=0)
    if len(sampled) > max_points:
        sampled = sampled.sample(n=max_points, random_state=seed)
    return sampled


st.set_page_config(page_title="NYC Taxi Latent Explorer", page_icon="🚕", layout="wide")
inject_styles()
init_state()

st.title("NYC Taxi Latent Explorer")
st.caption("Train an autoencoder on 10,000 NYC trips and inspect latent clusters through hover + sidebar filtering.")

filter_col = "None"
filter_kind = "none"
selected_categories: list[Any] = []
selected_range: tuple[float, float] | None = None
color_by = None
show_all_points = False
highlight_categories: list[str] = []

with st.sidebar:
    st.header("Controls")

    with st.container(border=True):
        st.markdown("**1) Data Controls**")
        st.caption("SODA fetch is fixed at $limit=10000.")
        where_filter = st.text_input("Optional SoQL $where", value="trip_distance > 0")
        force_refresh = st.checkbox("Force refresh", value=False)
        fetch_clicked = st.button("Fetch 10,000 Rows", use_container_width=True, type="primary")

        if fetch_clicked:
            where_value = where_filter.strip() or None
            if force_refresh:
                cached_fetch_and_preprocess.clear()
            with st.spinner("Fetching + preprocessing..."):
                rows, df_clean = cached_fetch_and_preprocess(where_value, force_refresh)
            st.session_state.raw_rows = rows
            st.session_state.df_clean = df_clean
            st.session_state.trained_model = None
            st.session_state.latent_z = None
            st.session_state.loss_history = {"train_loss": [], "val_loss": []}
            st.session_state.X = None
            st.session_state.X_raw = None
            st.session_state.scaler = None
            st.session_state.embedding_df_index = None
            st.session_state.selected_point_ids = []

            available_after_fetch = get_available_features(df_clean)
            if not st.session_state.selected_features:
                prioritized = [feature for feature in DEFAULT_FEATURE_PRIORITY if feature in available_after_fetch]
                remainder = [feature for feature in available_after_fetch if feature not in prioritized]
                st.session_state.selected_features = (prioritized + remainder)[: min(6, len(available_after_fetch))]

        if st.session_state.raw_rows:
            preview_cols = sorted(st.session_state.raw_rows[0].keys())
            st.caption("Column preview")
            st.caption(", ".join(preview_cols[:18]) + (" ..." if len(preview_cols) > 18 else ""))

    df_clean = st.session_state.df_clean
    available_features = get_available_features(df_clean) if isinstance(df_clean, pd.DataFrame) and not df_clean.empty else []

    with st.container(border=True):
        st.markdown("**2) Features**")
        st.session_state.selected_features = [
            feature for feature in st.session_state.selected_features if feature in available_features
        ]
        st.multiselect(
            "Training features",
            options=available_features,
            key="selected_features",
        )
        standardize = st.toggle("Standardize features", value=bool(st.session_state.standardize_enabled))
        st.session_state.standardize_enabled = bool(standardize)
        compress_tails = st.toggle("Compress heavy tails (log1p)", value=True)
        st.session_state.compress_heavy_tails = bool(compress_tails)

    with st.container(border=True):
        st.markdown("**3) Autoencoder Hyperparams**")
        hp = st.session_state.model_hyperparams
        hidden_sizes_text = st.text_input("Hidden sizes (comma-separated)", value=",".join(str(v) for v in hp.get("hidden_sizes", [128, 64])))
        col1, col2 = st.columns(2)
        epochs = col1.number_input("Epochs", min_value=1, max_value=2000, value=int(hp.get("epochs", 50)), step=1)
        batch_size = col2.number_input("Batch size", min_value=8, max_value=10000, value=int(hp.get("batch_size", 256)), step=8)
        lr = st.number_input("Learning rate", min_value=1e-6, max_value=1.0, value=float(hp.get("lr", 1e-3)), format="%.6f")
        weight_decay = st.number_input("Weight decay", min_value=0.0, max_value=1.0, value=float(hp.get("weight_decay", 0.0)), format="%.6f")
        dropout = st.slider("Dropout", min_value=0.0, max_value=0.9, value=float(hp.get("dropout", 0.0)), step=0.05)
        seed = st.number_input("Seed", min_value=0, max_value=999999, value=int(hp.get("seed", 42)), step=1)
        st.markdown("**Denoising & Regularization**")
        input_noise_factor = st.slider(
            "Input noise factor",
            min_value=0.0,
            max_value=1.0,
            value=float(hp.get("input_noise_factor", 0.0)),
            step=0.01,
            help="Adds Gaussian noise to inputs during training for denoising autoencoding.",
        )
        orthogonalize_latent_space = st.checkbox(
            "Orthogonalize latent space",
            value=bool(hp.get("orthogonalize_latent_space", False)),
            help="Adds a penalty that discourages correlation between latent dimensions.",
        )
        orthogonalization_weight = st.slider(
            "Orthogonalization weight",
            min_value=0.0,
            max_value=2.0,
            value=float(hp.get("orthogonalization_weight", 0.1)),
            step=0.01,
            help="Higher values enforce stronger latent decorrelation.",
            disabled=not orthogonalize_latent_space,
        )

        try:
            hidden_sizes = parse_hidden_sizes(hidden_sizes_text)
            hidden_sizes_valid = True
        except ValueError as exc:
            hidden_sizes = hp.get("hidden_sizes", [128, 64])
            hidden_sizes_valid = False
            st.error(str(exc))

        st.session_state.model_hyperparams = {
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "hidden_sizes": hidden_sizes,
            "dropout": float(dropout),
            "seed": int(seed),
            "input_noise_factor": float(input_noise_factor),
            "orthogonalize_latent_space": bool(orthogonalize_latent_space),
            "orthogonalization_weight": float(orthogonalization_weight),
        }

    with st.container(border=True):
        st.markdown("**4) Actions + Inspection Filters**")
        train_clicked = st.button("Train Autoencoder", use_container_width=True, type="primary", disabled=not hidden_sizes_valid)
        ablation_clicked = st.button("Run Ablation (6 x 10 epochs)", use_container_width=True)
        reset_clicked = st.button("Reset model", use_container_width=True)
        if reset_clicked:
            st.session_state.trained_model = None
            st.session_state.latent_z = None
            st.session_state.loss_history = {"train_loss": [], "val_loss": []}
            st.session_state.X = None
            st.session_state.X_raw = None
            st.session_state.scaler = None
            st.session_state.embedding_df_index = None
            st.session_state.ablation_results = []

        if ablation_clicked:
            if not isinstance(df_clean, pd.DataFrame) or df_clean.empty:
                st.error("Load data first before running ablation.")
            else:
                with st.spinner("Running 6 quick ablation models..."):
                    try:
                        ablation_results, ablation_features = run_ablation_suite(df_clean, seed=int(st.session_state.model_hyperparams.get("seed", 42)))
                        st.session_state.ablation_results = ablation_results
                        st.success(f"Ablation complete on SAFE features: {ablation_features}")
                    except ValueError as exc:
                        st.error(str(exc))

        color_options = ["None"]
        if isinstance(df_clean, pd.DataFrame) and not df_clean.empty:
            color_options.extend(sorted(df_clean.columns.tolist()))
        color_choice = st.selectbox("Color by", options=color_options, index=0)
        color_by = None if color_choice == "None" else color_choice
        show_all_points = st.checkbox("Show all points", value=False)

        highlight_categories = []
        if (
            color_by is not None
            and isinstance(df_clean, pd.DataFrame)
            and color_by in df_clean.columns
            and not pd.api.types.is_numeric_dtype(df_clean[color_by])
        ):
            category_options = sorted(df_clean[color_by].dropna().astype(str).unique().tolist())
            highlight_categories = st.multiselect("Highlight categories", options=category_options, default=[])

        filter_options = ["None"]
        if isinstance(df_clean, pd.DataFrame) and not df_clean.empty:
            filter_options.extend(sorted(df_clean.columns.tolist()))
        filter_col = st.selectbox("Inspect filter column", options=filter_options, index=0, help="Use sidebar filtering to inspect subsets.")

        if filter_col != "None" and isinstance(df_clean, pd.DataFrame) and filter_col in df_clean.columns:
            if pd.api.types.is_numeric_dtype(df_clean[filter_col]):
                filter_kind = "numeric"
                numeric_series = pd.to_numeric(df_clean[filter_col], errors="coerce").dropna()
                if not numeric_series.empty:
                    min_value = float(numeric_series.min())
                    max_value = float(numeric_series.max())
                    selected_range = st.slider("Numeric range", min_value=min_value, max_value=max_value, value=(min_value, max_value))
            else:
                filter_kind = "categorical"
                categories = sorted(df_clean[filter_col].dropna().astype(str).unique().tolist())
                selected_categories = st.multiselect("Categories", options=categories, default=categories[: min(5, len(categories))])

section_a = st.container(border=True)
with section_a:
    st.markdown("<div class='card-title'>A) Data Summary</div>", unsafe_allow_html=True)
    if isinstance(st.session_state.df_clean, pd.DataFrame) and not st.session_state.df_clean.empty:
        df_main = st.session_state.df_clean
        metric_col1, metric_col2, metric_col3 = st.columns(3)
        metric_col1.metric("Rows", f"{len(df_main):,}")
        metric_col2.metric("Columns", f"{df_main.shape[1]:,}")
        metric_col3.metric("Selected Features", f"{len(st.session_state.selected_features):,}")
    else:
        st.info("No data loaded yet. Use the sidebar to fetch 10,000 rows.")

section_b = st.container(border=True)
with section_b:
    st.markdown("<div class='card-title'>B) Training Status</div>", unsafe_allow_html=True)
    progress_bar = st.progress(0.0)
    status_text = st.empty()

    if train_clicked:
        if not isinstance(st.session_state.df_clean, pd.DataFrame) or st.session_state.df_clean.empty:
            status_text.error("Load data first before training.")
        elif not st.session_state.selected_features:
            status_text.error("Select at least one feature for training.")
        else:
            train_df = st.session_state.df_clean.copy()
            st.session_state.embedding_df_index = train_df.index.to_numpy(copy=True)
            x_matrix_raw, _ = build_feature_matrix(
                train_df,
                st.session_state.selected_features,
                standardize=False,
            )
            x_matrix_ready = transform_heavy_tails(
                x_matrix_raw,
                st.session_state.selected_features,
                bool(st.session_state.get("compress_heavy_tails", True)),
            )
            st.session_state.X_raw = x_matrix_ready

            def progress_callback(epoch: int, total_epochs: int, metrics: dict[str, float]) -> None:
                progress_bar.progress(metrics.get("progress", epoch / total_epochs))
                status_text.info(
                    f"Epoch {epoch}/{total_epochs}  ·  Train: {metrics.get('train_loss', float('nan')):.6f}  ·  Val: {metrics.get('val_loss', float('nan')):.6f}"
                )

            with st.spinner("Training autoencoder..."):
                model, history, latent_z, scaler = train_autoencoder(
                    x_matrix_ready,
                    hyperparams=st.session_state.model_hyperparams,
                    standardize=standardize,
                    progress_callback=progress_callback,
                )

            if standardize and scaler is not None:
                st.session_state.X = scaler.transform(x_matrix_ready)
            else:
                st.session_state.X = x_matrix_ready

            assert st.session_state.X is not None
            assert st.session_state.latent_z is None or True
            assert latent_z.shape[0] == st.session_state.X.shape[0], "Latent Z and X row counts must match"
            assert latent_z.shape[0] == len(st.session_state.embedding_df_index), "Latent Z and dataframe index must align"

            st.session_state.scaler = scaler
            st.session_state.trained_model = model
            st.session_state.loss_history = history
            st.session_state.latent_z = latent_z
            append_worklog(st.session_state.selected_features, st.session_state.model_hyperparams, history)
            status_text.success("Training complete.")

    history = st.session_state.loss_history
    if history and history.get("train_loss"):
        train_loss = pd.to_numeric(pd.Series(history.get("train_loss", [])), errors="coerce").dropna().tolist()
        val_loss = pd.to_numeric(pd.Series(history.get("val_loss", [])), errors="coerce").dropna().tolist()
        n_epochs = min(len(train_loss), len(val_loss)) if val_loss else len(train_loss)
        if n_epochs > 0:
            loss_df = pd.DataFrame(
                {
                    "epoch": list(range(1, n_epochs + 1)),
                    "train_loss": train_loss[:n_epochs],
                    "val_loss": val_loss[:n_epochs] if val_loss else [None] * n_epochs,
                }
            )
            loss_long = loss_df.melt(id_vars="epoch", var_name="split", value_name="mse_loss").dropna(subset=["mse_loss"])
            loss_fig = px.line(loss_long, x="epoch", y="mse_loss", color="split", markers=True, title="Train vs Validation Loss")
            loss_fig.update_layout(legend_title_text="", xaxis=dict(dtick=1), modebar_remove=DRAW_BUTTONS + ["lasso2d", "select2d"])
            st.plotly_chart(
                loss_fig,
                use_container_width=True,
                key="loss_chart",
                config={"displayModeBar": False, "staticPlot": True, "displaylogo": False},
            )

section_c = st.container(border=True)
with section_c:
    st.markdown("<div class='card-title'>C) Latent 2D Scatter</div>", unsafe_allow_html=True)
    if st.session_state.latent_z is not None and isinstance(st.session_state.df_clean, pd.DataFrame):
        try:
            z_plot, invalid_count = sanitize_latent(st.session_state.latent_z)
            if invalid_count > 0:
                st.warning(f"Latent embedding had {invalid_count} invalid values; replaced with column medians for plotting.")

            if st.session_state.embedding_df_index is not None:
                scatter_df = st.session_state.df_clean.loc[st.session_state.embedding_df_index].copy()
            else:
                scatter_df = st.session_state.df_clean.copy()

            x_viz_raw = None
            if st.session_state.selected_features:
                x_viz_raw, _ = build_feature_matrix(
                    scatter_df,
                    st.session_state.selected_features,
                    standardize=False,
                )
                x_viz_ready = transform_heavy_tails(
                    x_viz_raw,
                    st.session_state.selected_features,
                    bool(st.session_state.get("compress_heavy_tails", True)),
                )
                if st.session_state.standardize_enabled and st.session_state.scaler is not None:
                    st.session_state.X = st.session_state.scaler.transform(x_viz_ready)
                else:
                    st.session_state.X = x_viz_ready

            if len(scatter_df) != len(z_plot):
                st.error("Latent embedding and dataframe row counts differ. Please retrain.")
            else:
                assert st.session_state.X is not None, "X must be available for alignment checks"
                assert len(scatter_df) == st.session_state.X.shape[0] == z_plot.shape[0], "df/X/Z must have identical row counts"

                if st.session_state.embedding_df_index is not None:
                    assert np.array_equal(scatter_df.index.to_numpy(), st.session_state.embedding_df_index), "Scatter df index must align with embedding index"

                if st.session_state.selected_point_ids:
                    selected_id = st.session_state.selected_point_ids[0]
                    assert selected_id in scatter_df.index, "Selected point id must exist in dataframe index"
                    selected_pos = scatter_df.index.get_loc(selected_id)
                    if isinstance(selected_pos, slice):
                        selected_pos = selected_pos.start
                    if isinstance(selected_pos, np.ndarray):
                        selected_pos = int(selected_pos[0])

                    assert isinstance(selected_pos, (int, np.integer)), "Selected position must resolve to a single row index"
                    assert z_plot[selected_pos].shape[0] >= 2, "Selected row must map to a valid latent vector"

                    if x_viz_raw is not None and st.session_state.X_raw is not None:
                        assert np.allclose(x_viz_ready[selected_pos], st.session_state.X_raw[selected_pos], atol=1e-6, rtol=1e-5), (
                            "Selected point id must map to the same raw X row used for latent Z"
                        )

                scatter_df["latent_x"] = z_plot[:, 0]
                scatter_df["latent_y"] = z_plot[:, 1]
                scatter_df["row_id"] = scatter_df.index.to_numpy()
                hover_text = (
                    scatter_df["hover_label"].fillna("N/A").astype(str)
                    if "hover_label" in scatter_df.columns
                    else pd.Series(["N/A"] * len(scatter_df), index=scatter_df.index)
                )
                scatter_df["hover_text"] = hover_text

                plot_df = scatter_df
                if not show_all_points:
                    plot_df = stratified_sample_df(
                        scatter_df,
                        color_by,
                        max_points=3000,
                        seed=int(st.session_state.model_hyperparams.get("seed", 42)),
                    )

                if color_by is not None and color_by in plot_df.columns:
                    if highlight_categories and not pd.api.types.is_numeric_dtype(plot_df[color_by]):
                        plot_df = plot_df.copy()
                        color_values = plot_df[color_by].fillna("N/A").astype(str)
                        highlighted = set(highlight_categories)
                        plot_df["_display_color"] = np.where(color_values.isin(highlighted), color_values, "Other")

                        color_map: dict[str, str] = {"Other": "#BFC5CF"}
                        palette = px.colors.qualitative.Plotly
                        highlighted_values = sorted([value for value in plot_df["_display_color"].unique().tolist() if value != "Other"])
                        for idx, cat in enumerate(highlighted_values):
                            color_map[cat] = palette[idx % len(palette)]

                        fig = px.scatter(
                            plot_df,
                            x="latent_x",
                            y="latent_y",
                            color="_display_color",
                            custom_data=["row_id"],
                            template="plotly_white",
                            render_mode="webgl",
                            color_discrete_map=color_map,
                        )
                    else:
                        fig = px.scatter(
                            plot_df,
                            x="latent_x",
                            y="latent_y",
                            color=color_by,
                            custom_data=["row_id"],
                            template="plotly_white",
                            render_mode="webgl",
                        )
                else:
                    fig = px.scatter(
                        plot_df,
                        x="latent_x",
                        y="latent_y",
                        custom_data=["row_id"],
                        template="plotly_white",
                        render_mode="webgl",
                    )

                fig.update_traces(
                    hovertext=plot_df["hover_text"],
                    hovertemplate="ID: %{customdata[0]}<br>%{hovertext}<extra></extra>",
                    marker={"size": 4.5, "opacity": 0.52},
                )

                if highlight_categories and color_by is not None and color_by in plot_df.columns and not pd.api.types.is_numeric_dtype(plot_df[color_by]):
                    for trace in fig.data:
                        if trace.name == "Other":
                            trace.marker.opacity = 0.08
                            trace.marker.color = "#BFC5CF"
                        else:
                            trace.marker.opacity = 0.52
                            trace.marker.size = 4.5

                fig.update_layout(
                    title="Latent Space Projection",
                    xaxis_title="Latent Dimension 1",
                    yaxis_title="Latent Dimension 2",
                    template="plotly_white",
                    dragmode="zoom",
                    modebar_remove=DRAW_BUTTONS,
                )
                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    config={
                        "modeBarButtonsToRemove": DRAW_BUTTONS + ["lasso2d", "select2d"],
                        "displaylogo": False,
                    },
                )
        except ValueError as exc:
            st.error(str(exc))
    else:
        st.info("Train the autoencoder to display latent points.")

section_d = st.container(border=True)
section_e = st.container(border=True)

with section_e:
    st.markdown("<div class='card-title'>E) Ablation Runner (6 Quick Models)</div>", unsafe_allow_html=True)
    ablation_results = st.session_state.ablation_results
    if ablation_results:
        for idx in range(0, len(ablation_results), 2):
            cols = st.columns(2)
            for offset, col in enumerate(cols):
                result_idx = idx + offset
                if result_idx >= len(ablation_results):
                    continue
                run = ablation_results[result_idx]
                with col:
                    st.markdown(f"**{run['label']}**")
                    st.caption(
                        f"train={run['train_loss']:.5f} · val={run['val_loss']:.5f} · "
                        f"var(z1)={run['z_var_1']:.4f} · var(z2)={run['z_var_2']:.4f}"
                    )
                    z_run = np.asarray(run["z"], dtype=float)
                    run_df = pd.DataFrame({"latent_x": z_run[:, 0], "latent_y": z_run[:, 1]})
                    run_fig = px.scatter(run_df, x="latent_x", y="latent_y", title=run["label"])
                    run_fig.update_traces(marker={"size": 5, "opacity": 0.7})
                    run_fig.update_layout(
                        height=280,
                        xaxis_title="z1",
                        yaxis_title="z2",
                        modebar_remove=DRAW_BUTTONS,
                        showlegend=False,
                    )
                    st.plotly_chart(
                        run_fig,
                        use_container_width=True,
                        config={"displaylogo": False, "modeBarButtonsToRemove": DRAW_BUTTONS},
                    )
    else:
        st.info("Click 'Run Ablation (6 x 10 epochs)' in sidebar to compare optimizer/nonlinearity settings.")

with section_d:
    st.markdown("<div class='card-title'>D) Selection Inspector (Sidebar Filter)</div>", unsafe_allow_html=True)
    if isinstance(st.session_state.df_clean, pd.DataFrame) and not st.session_state.df_clean.empty:
        selected_df = st.session_state.df_clean.copy()

        if filter_col != "None" and filter_col in selected_df.columns:
            if filter_kind == "numeric" and selected_range is not None:
                series = pd.to_numeric(selected_df[filter_col], errors="coerce")
                selected_df = selected_df[(series >= selected_range[0]) & (series <= selected_range[1])]
            elif filter_kind == "categorical" and selected_categories:
                selected_df = selected_df[selected_df[filter_col].astype(str).isin(selected_categories)]

        stats_col1, stats_col2, stats_col3 = st.columns(3)
        stats_col1.metric("Selected Trips", f"{len(selected_df):,}")
        if "fare_amount" in selected_df.columns and not selected_df.empty:
            stats_col2.metric("Avg Fare", f"{selected_df['fare_amount'].mean():.2f}")
        if "trip_distance" in selected_df.columns and not selected_df.empty:
            stats_col3.metric("Avg Distance", f"{selected_df['trip_distance'].mean():.2f}")

        if "payment_type" in selected_df.columns and not selected_df.empty and not selected_df["payment_type"].mode().empty:
            st.caption(f"Common payment type: {selected_df['payment_type'].mode().iloc[0]}")

        st.dataframe(selected_df.head(50), use_container_width=True, height=320)
    else:
        st.info("Load data to inspect trips.")

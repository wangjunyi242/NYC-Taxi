from __future__ import annotations

import importlib
from typing import Any


DEFAULT_HYPERPARAMS: dict[str, Any] = {
	"epochs": 50,
	"batch_size": 256,
	"lr": 1e-3,
	"weight_decay": 0.0,
	"hidden_sizes": [128, 64],
	"dropout": 0.0,
	"seed": 42,
	"input_noise_factor": 0.0,
	"orthogonalize_latent_space": False,
	"orthogonalization_weight": 0.1,
}


def init_state() -> None:
	streamlit = importlib.import_module("streamlit")
	state = streamlit.session_state

	state.setdefault("raw_rows", None)
	state.setdefault("df_clean", None)
	state.setdefault("X", None)
	state.setdefault("X_raw", None)
	state.setdefault("scaler", None)
	state.setdefault("standardize_enabled", True)
	state.setdefault("embedding_df_index", None)
	state.setdefault("selected_features", [])

	state.setdefault("model_hyperparams", DEFAULT_HYPERPARAMS.copy())

	state.setdefault("trained_model", None)
	state.setdefault("latent_z", None)
	state.setdefault("loss_history", {"train_loss": [], "val_loss": []})

	state.setdefault("selected_point_ids", [])
	state.setdefault("ablation_results", [])

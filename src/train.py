from __future__ import annotations

import random
from typing import Any, Callable

import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

try:
	from .model import Autoencoder
except ImportError:
	from model import Autoencoder


ProgressCallback = Callable[[int, int, dict[str, float]], None]


def _set_deterministic_seed(seed: int) -> None:
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)
	torch.backends.cudnn.deterministic = True
	torch.backends.cudnn.benchmark = False


def _build_loaders(
	x_train: np.ndarray,
	x_val: np.ndarray,
	batch_size: int,
	seed: int,
) -> tuple[DataLoader, DataLoader]:
	if x_train.ndim != 2 or x_val.ndim != 2:
		raise ValueError("x_train and x_val must be 2D numpy arrays")
	if x_train.shape[0] < 1 or x_val.shape[0] < 1:
		raise ValueError("x_train and x_val must contain at least 1 row each")

	x_train_tensor = torch.from_numpy(x_train).float()
	x_val_tensor = torch.from_numpy(x_val).float()

	train_ds = TensorDataset(x_train_tensor)
	val_ds = TensorDataset(x_val_tensor)

	generator = torch.Generator()
	generator.manual_seed(seed)

	train_loader = DataLoader(
		train_ds,
		batch_size=batch_size,
		shuffle=True,
		drop_last=False,
		generator=generator,
	)
	val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)
	return train_loader, val_loader


def _split_indices(n_samples: int, seed: int, train_fraction: float = 0.9) -> tuple[np.ndarray, np.ndarray]:
	if n_samples < 2:
		raise ValueError("X must contain at least 2 rows for train/val split")

	rng = np.random.default_rng(seed)
	indices = rng.permutation(n_samples)
	split_idx = max(1, int(n_samples * train_fraction))
	if split_idx >= n_samples:
		split_idx = n_samples - 1

	return indices[:split_idx], indices[split_idx:]


def _compute_epoch_loss(model: Autoencoder, loader: DataLoader, criterion: nn.Module, device: torch.device) -> float:
	model.eval()
	total_loss = 0.0
	total_samples = 0
	with torch.no_grad():
		for (batch_x,) in loader:
			batch_x = batch_x.to(device)
			recon_x, _ = model(batch_x)
			loss = criterion(recon_x, batch_x)
			batch_size = batch_x.size(0)
			total_loss += loss.item() * batch_size
			total_samples += batch_size

	if total_samples == 0:
		return 0.0
	return total_loss / total_samples


def _orthogonality_penalty(latent: torch.Tensor) -> torch.Tensor:
	if latent.ndim != 2 or latent.size(0) < 2:
		return torch.zeros((), device=latent.device)

	centered = latent - latent.mean(dim=0, keepdim=True)
	cov = (centered.T @ centered) / max(centered.size(0) - 1, 1)
	identity = torch.eye(cov.size(0), device=latent.device, dtype=latent.dtype)
	off_diag = cov * (1.0 - identity)
	return (off_diag ** 2).mean()


def _compute_epoch_objective(
	model: Autoencoder,
	loader: DataLoader,
	criterion: nn.Module,
	device: torch.device,
	orthogonalize_latent_space: bool,
	orthogonalization_weight: float,
) -> float:
	model.eval()
	total_objective = 0.0
	total_samples = 0
	with torch.no_grad():
		for (batch_x,) in loader:
			batch_x = batch_x.to(device)
			recon_x, latent = model(batch_x)
			recon_loss = criterion(recon_x, batch_x)
			objective = recon_loss
			if orthogonalize_latent_space and orthogonalization_weight > 0:
				objective = objective + orthogonalization_weight * _orthogonality_penalty(latent)
			batch_size = batch_x.size(0)
			total_objective += objective.item() * batch_size
			total_samples += batch_size

	if total_samples == 0:
		return 0.0
	return total_objective / total_samples


def train_autoencoder(
	X: np.ndarray,
	hyperparams: dict[str, Any],
	standardize: bool = True,
	progress_callback: ProgressCallback | None = None,
) -> tuple[Autoencoder, dict[str, list[float]], np.ndarray, StandardScaler | None]:
	epochs = int(hyperparams.get("epochs", 50))
	batch_size = int(hyperparams.get("batch_size", 256))
	lr = float(hyperparams.get("lr", 1e-3))
	weight_decay = float(hyperparams.get("weight_decay", 0.0))
	hidden_sizes = hyperparams.get("hidden_sizes", [128, 64])
	dropout = float(hyperparams.get("dropout", 0.0))
	seed = int(hyperparams.get("seed", 42))
	bottleneck_dim = int(hyperparams.get("bottleneck_dim", 2))
	nonlinearity = str(hyperparams.get("nonlinearity", "ReLU"))
	optimizer_name = str(hyperparams.get("optimizer", "Adam"))
	input_noise_factor = float(hyperparams.get("input_noise_factor", 0.0))
	orthogonalize_latent_space = bool(hyperparams.get("orthogonalize_latent_space", False))
	orthogonalization_weight = float(hyperparams.get("orthogonalization_weight", 0.1))

	if epochs <= 0:
		raise ValueError("epochs must be > 0")
	if batch_size <= 0:
		raise ValueError("batch_size must be > 0")
	if lr <= 0:
		raise ValueError("lr must be > 0")
	if input_noise_factor < 0:
		raise ValueError("input_noise_factor must be >= 0")
	if orthogonalization_weight < 0:
		raise ValueError("orthogonalization_weight must be >= 0")

	x_array = np.asarray(X, dtype=np.float32)
	if x_array.ndim != 2:
		raise ValueError("X must be a 2D array")
	if x_array.shape[0] < 2:
		raise ValueError("X must contain at least 2 rows")

	_set_deterministic_seed(seed)
	train_indices, val_indices = _split_indices(x_array.shape[0], seed=seed, train_fraction=0.9)
	x_train_raw = x_array[train_indices]
	x_val_raw = x_array[val_indices]

	scaler: StandardScaler | None = None
	if standardize:
		scaler = StandardScaler()
		x_train = scaler.fit_transform(x_train_raw).astype(np.float32)
		x_val = scaler.transform(x_val_raw).astype(np.float32)
		x_for_inference = scaler.transform(x_array).astype(np.float32)
	else:
		x_train = x_train_raw
		x_val = x_val_raw
		x_for_inference = x_array

	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	train_loader, val_loader = _build_loaders(x_train=x_train, x_val=x_val, batch_size=batch_size, seed=seed)

	model = Autoencoder(
		input_dim=x_array.shape[1],
		hidden_layers=hidden_sizes,
		bottleneck_dim=bottleneck_dim,
		dropout=dropout,
		activation=nonlinearity,
		init_weights=True,
	).to(device)

	criterion = nn.MSELoss()
	optimizer_key = optimizer_name.strip().lower()
	if optimizer_key == "adam":
		optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
	elif optimizer_key == "adamw":
		optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
	else:
		raise ValueError("optimizer must be Adam or AdamW")

	history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

	for epoch in range(1, epochs + 1):
		model.train()
		total_loss = 0.0
		total_samples = 0

		for (batch_x,) in train_loader:
			batch_x = batch_x.to(device)
			if input_noise_factor > 0:
				noisy_batch = batch_x + input_noise_factor * torch.randn_like(batch_x)
			else:
				noisy_batch = batch_x
			optimizer.zero_grad(set_to_none=True)
			recon_x, latent = model(noisy_batch)
			recon_loss = criterion(recon_x, batch_x)
			objective = recon_loss
			if orthogonalize_latent_space and orthogonalization_weight > 0:
				objective = objective + orthogonalization_weight * _orthogonality_penalty(latent)
			objective.backward()
			optimizer.step()

			batch_n = batch_x.size(0)
			total_loss += objective.item() * batch_n
			total_samples += batch_n

		train_loss = total_loss / max(total_samples, 1)
		val_loss = _compute_epoch_objective(
			model,
			val_loader,
			criterion,
			device,
			orthogonalize_latent_space=orthogonalize_latent_space,
			orthogonalization_weight=orthogonalization_weight,
		)

		history["train_loss"].append(float(train_loss))
		history["val_loss"].append(float(val_loss))

		if progress_callback is not None:
			progress_callback(
				epoch,
				epochs,
				{
					"train_loss": float(train_loss),
					"val_loss": float(val_loss),
					"progress": float(epoch / epochs),
				},
			)

	model.eval()
	with torch.no_grad():
		x_tensor = torch.from_numpy(x_for_inference).float().to(device)
		_, latent = model(x_tensor)
		z = latent.detach().cpu().numpy()

	return model, history, z, scaler

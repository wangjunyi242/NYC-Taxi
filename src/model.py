from __future__ import annotations

from typing import Iterable

import torch
from torch import nn


def _init_linear_weights(module: nn.Module) -> None:
	if isinstance(module, nn.Linear):
		nn.init.xavier_uniform_(module.weight)
		if module.bias is not None:
			nn.init.zeros_(module.bias)


def _activation_layer(name: str) -> nn.Module:
	key = str(name).strip().lower()
	if key == "relu":
		return nn.ReLU()
	if key == "gelu":
		return nn.GELU()
	if key in {"leakyrelu", "leaky_relu", "leaky-relu"}:
		return nn.LeakyReLU(negative_slope=0.01)
	raise ValueError("activation must be one of: ReLU, GELU, LeakyReLU")


class Autoencoder(nn.Module):
	def __init__(
		self,
		input_dim: int,
		hidden_layers: Iterable[int] = (128, 64),
		bottleneck_dim: int = 2,
		dropout: float = 0.0,
		activation: str = "ReLU",
		init_weights: bool = True,
	) -> None:
		super().__init__()

		if input_dim <= 0:
			raise ValueError("input_dim must be > 0")
		if bottleneck_dim <= 0:
			raise ValueError("bottleneck_dim must be > 0")
		if dropout < 0.0 or dropout >= 1.0:
			raise ValueError("dropout must be in [0.0, 1.0)")

		hidden_dims = list(hidden_layers)
		if not hidden_dims:
			raise ValueError("hidden_layers cannot be empty")

		self.input_dim = input_dim
		self.hidden_layers = hidden_dims
		self.bottleneck_dim = bottleneck_dim
		self.activation = activation

		self.encoder = self._build_encoder(input_dim, hidden_dims, bottleneck_dim, dropout, activation)
		self.decoder = self._build_decoder(input_dim, hidden_dims, bottleneck_dim, dropout, activation)

		if init_weights:
			self.apply(_init_linear_weights)

	@staticmethod
	def _build_encoder(
		input_dim: int,
		hidden_dims: list[int],
		bottleneck_dim: int,
		dropout: float,
		activation: str,
	) -> nn.Sequential:
		layers: list[nn.Module] = []
		prev_dim = input_dim

		for hidden_dim in hidden_dims:
			layers.append(nn.Linear(prev_dim, hidden_dim))
			layers.append(_activation_layer(activation))
			if dropout > 0:
				layers.append(nn.Dropout(dropout))
			prev_dim = hidden_dim

		layers.append(nn.Linear(prev_dim, bottleneck_dim))
		return nn.Sequential(*layers)

	@staticmethod
	def _build_decoder(
		input_dim: int,
		hidden_dims: list[int],
		bottleneck_dim: int,
		dropout: float,
		activation: str,
	) -> nn.Sequential:
		layers: list[nn.Module] = []
		prev_dim = bottleneck_dim

		for hidden_dim in reversed(hidden_dims):
			layers.append(nn.Linear(prev_dim, hidden_dim))
			layers.append(_activation_layer(activation))
			if dropout > 0:
				layers.append(nn.Dropout(dropout))
			prev_dim = hidden_dim

		layers.append(nn.Linear(prev_dim, input_dim))
		return nn.Sequential(*layers)

	def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
		latent = self.encoder(x)
		reconstructed = self.decoder(latent)
		return reconstructed, latent

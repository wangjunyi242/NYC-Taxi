from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def make_latent_scatter(
	df: pd.DataFrame,
	z: np.ndarray,
	color_by: str | None,
	hover_text_col: str = "hover_label",
) -> go.Figure:
	z_array = np.asarray(z)
	if z_array.ndim != 2 or z_array.shape[1] < 2:
		raise ValueError("z must be a 2D array with at least 2 columns")
	if len(df) != z_array.shape[0]:
		raise ValueError("df and z must have the same number of rows")

	plot_df = pd.DataFrame(
		{
			"latent_x": z_array[:, 0],
			"latent_y": z_array[:, 1],
		}
	)

	if hover_text_col in df.columns:
		hover_text = df[hover_text_col].fillna("N/A").astype(str)
	else:
		hover_text = pd.Series(["N/A"] * len(df))

	plot_df["hover_text"] = hover_text.to_numpy()
	plot_df["row_id"] = df.index.to_numpy()

	custom_data_cols = ["row_id"]

	if color_by is not None and color_by in df.columns:
		plot_df[color_by] = df[color_by]
		fig = px.scatter(
			plot_df,
			x="latent_x",
			y="latent_y",
			color=color_by,
			custom_data=custom_data_cols,
		)
	else:
		fig = px.scatter(
			plot_df,
			x="latent_x",
			y="latent_y",
			custom_data=custom_data_cols,
		)

	fig.update_traces(
		hovertemplate="ID: %{customdata[0]}<br>%{hovertext}<extra></extra>",
		hovertext=plot_df["hover_text"],
		mode="markers",
		marker={"size": 7, "opacity": 0.8},
	)

	fig.update_layout(
		title="Latent Space Projection",
		xaxis_title="Latent Dimension 1",
		yaxis_title="Latent Dimension 2",
		dragmode="lasso",
		modebar_remove=[
			"drawline",
			"drawopenpath",
			"drawclosedpath",
			"drawcircle",
			"drawrect",
			"eraseshape",
		],
	)

	return fig

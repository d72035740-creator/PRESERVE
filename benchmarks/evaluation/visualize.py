"""Draw evaluator-only planning evidence with no camera frames."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402


def motion_figure(grid, records, output):
    cells = np.asarray(grid.cells)
    raster = np.where(cells == "FREE", 1, np.where(cells == "OCCUPIED", 2, 0))
    low_x, low_y = grid.origin.x_m, grid.origin.y_m
    extent = (
        low_x,
        low_x + grid.width_cells * grid.resolution_m,
        low_y,
        low_y + grid.height_cells * grid.resolution_m,
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    for axis, (case, track, title) in zip(
        axes,
        (
            ("cart-quarter-turn", "production-se2", "Cart with quarter-turn · verified"),
            ("wide", "point-proxy", "Wide equipment · point route fails body audit"),
        ),
        strict=True,
    ):
        row = next(val for val in records if val["case"] == case and val["track"] == track)
        axis.imshow(
            raster,
            extent=extent,
            origin="lower",
            interpolation="none",
            cmap=ListedColormap(["#a7b3be", "#f9faf7", "#243247"]),
            vmin=0,
            vmax=2,
        )
        poses = row["poses"]
        if poses:
            axis.plot(
                [p["position"]["x_m"] for p in poses],
                [p["position"]["y_m"] for p in poses],
                color="#b12220",
                linewidth=2,
            )
        for name, marker in (("start", "o"), ("goal", "s")):
            x, y = row[name]["position"].values()
            yaw = row[name]["yaw_rad"]
            cosine, sine = np.cos(yaw), np.sin(yaw)
            body = np.asarray(row["equipment_exterior_m"]) @ [[cosine, sine], [-sine, cosine]]
            axis.add_patch(
                Polygon(
                    body + [x, y],
                    facecolor="#eaa894",
                    alpha=0.4,
                    edgecolor="#8b1a1a",
                    linewidth=1.5,
                )
            )
            axis.scatter(x, y, marker=marker, color="#b12220", s=25)
            axis.quiver(
                x,
                y,
                np.cos(yaw),
                np.sin(yaw),
                color="#b12220",
                angles="xy",
                scale_units="xy",
                scale=2.5,
            )
        axis.set_title(title, fontsize=10)
        axis.set(xlabel="Site x (m)", ylabel="Site y (m)")
        start = row["start"]["position"]
        axis.set_xlim(start["x_m"] - 1.25, start["x_m"] + 2.1)
        axis.set_ylim(start["y_m"] - 1.3, start["y_m"] + 2.1)
    fig.suptitle("Rohbau3D Site 01 · scan-derived planar reference", fontsize=13)
    fig.supxlabel(
        "White = free   ·   gray = unknown   ·   dark = occupied   ·   circle/square = endpoints"
    )
    fig.savefig(output, dpi=150)
    plt.close(fig)

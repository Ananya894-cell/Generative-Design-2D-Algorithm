from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon

from database_bridge import load_scrap_records


def main():
    records = load_scrap_records()

    if not records:
        print("No valid ScrapWMS polygons found.")
        return

    fig, ax = plt.subplots(figsize=(12, 8))

    for i, record in enumerate(records, start=1):
        polygon = record["polygon"]

        if polygon.is_empty:
            continue

        # Draw polygon
        coords = list(polygon.exterior.coords)
        patch = MplPolygon(
            coords,
            closed=True,
            facecolor="lightgreen",
            edgecolor="black",
            linewidth=1.5,
            alpha=0.8,
        )
        ax.add_patch(patch)

        # Label each scrap
        centroid = polygon.centroid
        ax.text(
            centroid.x,
            centroid.y,
            f"{i}\n{record['piece_id']}",
            ha="center",
            va="center",
            fontsize=8,
        )

    ax.set_aspect("equal", adjustable="box")
    ax.autoscale()
    ax.set_title("ScrapWMS Inventory Polygons")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.grid(True, alpha=0.25)

    output = Path(__file__).resolve().parent / "wms_inventory_test.png"
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.show()

    print(f"\nLoaded polygons: {len(records)}")
    print(f"Test image saved to: {output}")


if __name__ == "__main__":
    main()
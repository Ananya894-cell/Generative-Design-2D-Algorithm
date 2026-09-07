import json
import os
from datetime import datetime


def save_semantic_data(
        scrap_data,
        spatial_relationships,
        batch_number
):

    total_area = sum(
    scrap["area_cm2"] for scrap in scrap_data
)

    average_fill_ratio = round(
    sum(scrap["fill_ratio"] for scrap in scrap_data) / len(scrap_data),
    2
) if scrap_data else 0

    semantic_database = {
    "batch_number": batch_number,
    "asset_id": f"SESSION_{batch_number:03d}",
    "source": "scrap_measurement",
    "timestamp": datetime.utcnow().isoformat() + "Z",

    "total_scraps": len(scrap_data),
    "total_area_cm2": round(total_area, 2),
    "average_fill_ratio": average_fill_ratio,

    "shapes": [],
    "spatial_relationships": spatial_relationships
}
    for scrap in scrap_data:

        semantic_scrap = {
            "piece_name": scrap["piece_name"],
            "shape_type": scrap["shape_type"],

            "area_cm2": scrap["area_cm2"],

            "fill_ratio": scrap["fill_ratio"],
            "waste_ratio": scrap["waste_ratio"],
            "material_efficiency":
                scrap["material_efficiency"],

            "centroid_cm":
                scrap["centroid_cm"],

            "bounding_box":
                scrap["bounding_box"],

            "shape_confidence":
                scrap["shape_confidence"],

            "verified_shape":
                scrap["verified_shape"],

            "flag_reason":
                scrap["flag_reason"]
        }

        semantic_database["shapes"].append(
            semantic_scrap
        )

    output_path = (
        f"output/batch_{batch_number}_semantic.json"
    )

    with open(
        output_path,
        "w"
    ) as f:
        json.dump(
            semantic_database,
            f,
            indent=4
        )

    print(
        f"Semantic database saved: {output_path}"
    )
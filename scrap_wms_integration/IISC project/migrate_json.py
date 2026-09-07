import json
import os

OUTPUT_FOLDER = "output"


def migrate_database_json(filepath):
    with open(filepath, "r") as f:
        data = json.load(f)

    batch_number = data.get("batch_number", 0)

    # -----------------------------
    # Add required CDE metadata
    # -----------------------------
    data["asset_id"] = f"SESSION_{batch_number:03d}"
    data["source"] = data.get("source", "scrap_measurement")

    if "timestamp" not in data:
        data["timestamp"] = "2026-07-20T00:00:00Z"

    with open(filepath, "w") as f:
        json.dump(data, f, indent=4)

    print(f"Updated: {os.path.basename(filepath)}")


def migrate_semantic_json(filepath):
    with open(filepath, "r") as f:
        data = json.load(f)

    batch_number = data.get("batch_number", 0)

    # -----------------------------
    # Add required CDE metadata
    # -----------------------------
    data["asset_id"] = f"SESSION_{batch_number:03d}"
    data["source"] = data.get("source", "scrap_measurement")

    if "timestamp" not in data:
        data["timestamp"] = "2026-07-20T00:00:00Z"

    # -----------------------------
    # Add batch summary
    # -----------------------------
    shapes = data.get("shapes", [])

    total_scraps = len(shapes)

    total_area = round(
        sum(shape.get("area_cm2", 0) for shape in shapes),
        2
    )

    average_fill_ratio = round(
        sum(shape.get("fill_ratio", 0) for shape in shapes) / total_scraps,
        2
    ) if total_scraps else 0

    data["total_scraps"] = total_scraps
    data["total_area_cm2"] = total_area
    data["average_fill_ratio"] = average_fill_ratio

    with open(filepath, "w") as f:
        json.dump(data, f, indent=4)

    print(f"Updated: {os.path.basename(filepath)}")


def main():

    for filename in os.listdir(OUTPUT_FOLDER):

        filepath = os.path.join(OUTPUT_FOLDER, filename)

        if filename.endswith("_database.json"):
            migrate_database_json(filepath)

        elif filename.endswith("_semantic.json"):
            migrate_semantic_json(filepath)

    print("\nMigration Complete!")


if __name__ == "__main__":
    main()
    
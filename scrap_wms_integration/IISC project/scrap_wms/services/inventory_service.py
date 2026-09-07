"""
inventory_service.py

Business logic for ScrapWMS Inventory
"""

from database.database_manager import DatabaseManager


class InventoryService:

    def __init__(self):
        self.db = DatabaseManager()
        self.db.connect()

    # =====================================================
    # Total Scrap Count
    # =====================================================

    def get_total_scraps(self):

        query = """
        SELECT COUNT(*) AS total
        FROM scraps_measurements
        """

        result = self.db.fetch_one(query)

        return result["total"]

    # =====================================================
    # Get All Scrap Pieces
    # =====================================================

    def get_all_scraps(self):

        query = """
        SELECT
            scrap_id,
            batch_id,
            piece_name,
            shape_type,
            area_cm2,
            status,
            crop_image_path
        FROM scraps_measurements
        ORDER BY scrap_id
        """

        rows = self.db.fetch_all(query)

        inventory = []

        for row in rows:

            inventory.append({

                "scrap_id": row["scrap_id"],

                "piece": row["piece_name"],

                "shape": (
                    row["shape_type"]
                    .replace("_", " ")
                    .title()
                ),

                "area": round(row["area_cm2"], 2),

                "status": row["status"].title(),

                "batch": f"Batch {row['batch_id']}",

                "image": row["crop_image_path"]

            })

        return inventory

    # =====================================================
    # Close Database
    # =====================================================

    def close(self):
        self.db.disconnect()

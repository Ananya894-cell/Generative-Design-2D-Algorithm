"""
dashboard_service.py

Business logic for Dashboard
"""

from database.database_manager import DatabaseManager


class DashboardService:

    def __init__(self):
        self.db = DatabaseManager()
        self.db.connect()

    def get_dashboard_stats(self):

     print("Database Path:", self.db.connection)

     row = self.db.fetch_one("""
        SELECT
            COUNT(*) AS total_scraps,
            SUM(CASE WHEN status='available' THEN 1 ELSE 0 END) AS available,
            COUNT(DISTINCT shape_type) AS shapes
        FROM scraps_measurements
    """)

     batch_row = self.db.fetch_one("""
        SELECT COUNT(*) AS batches
        FROM batches
    """)

     print("Scrap Row:", dict(row))
     print("Batch Row:", dict(batch_row))

     return {
        "total_scraps": row["total_scraps"] or 0,
        "available": row["available"] or 0,
        "batches": batch_row["batches"] or 0,
        "shapes": row["shapes"] or 0,
    }
    def close(self):
        self.db.disconnect()
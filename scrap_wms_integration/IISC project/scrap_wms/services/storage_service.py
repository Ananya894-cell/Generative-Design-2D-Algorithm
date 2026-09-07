"""
Storage Service for ScrapWMS
Handles all warehouse storage operations.
"""

from database.database_manager import DatabaseManager


class StorageService:

    def __init__(self):
        self.db = DatabaseManager()

    # =====================================================
    # Get All Storage Locations
    # =====================================================

    def get_all_locations(self):

        query = """
        SELECT

            sl.location_id,

            sl.rack,
            sl.shelf,
            sl.bin,

            sl.status,
            sl.occupied,

            sm.piece_name,
            sm.shape_type,
            sm.crop_image_path

        FROM storage_locations sl

        LEFT JOIN scrap_storage ss
            ON sl.location_id = ss.location_id

        LEFT JOIN scraps_measurements sm
            ON ss.scrap_id = sm.scrap_id

        ORDER BY
            sl.rack,
            sl.shelf,
            sl.bin
        """

        rows = self.db.fetch_all(query)

        locations = []

        for row in rows:

            locations.append({

                "location_id": row["location_id"],

                "rack": row["rack"],
                "shelf": row["shelf"],
                "bin": row["bin"],

                "status": row["status"],
                "occupied": bool(row["occupied"]),

                "piece": row["piece_name"] or "-",
                "shape": row["shape_type"] or "-",

                "image": row["crop_image_path"]

            })

        return locations

    # =====================================================
    # Get Available Locations
    # =====================================================

    def get_available_locations(self):

        query = """
        SELECT

            location_id,
            rack,
            shelf,
            bin

        FROM storage_locations

        WHERE occupied = 0

        ORDER BY rack, shelf, bin
        """

        rows = self.db.fetch_all(query)

        locations = []

        for row in rows:

            locations.append({

                "location_id": row["location_id"],
                "rack": row["rack"],
                "shelf": row["shelf"],
                "bin": row["bin"]

            })

        return locations

    # =====================================================
    # Get Location By ID
    # =====================================================

    def get_location_by_id(self, location_id):

        query = """
        SELECT *

        FROM storage_locations

        WHERE location_id = ?
        """

        return self.db.fetch_one(query, (location_id,))

    # =====================================================
    # Assign Scrap To Storage
    # =====================================================

    def assign_storage(self, scrap_id, location_id):

        try:

            conn = self.db.connection

            if conn is None:
                self.db.connect()
                conn = self.db.connection

            cursor = conn.cursor()

            # ----------------------------------------
            # Update Scrap Status
            # ----------------------------------------

            cursor.execute(
                """
                UPDATE scraps_measurements

                SET status = 'Stored'

                WHERE scrap_id = ?
                """,
                (scrap_id,)
            )

            # ----------------------------------------
            # Update Storage Location
            # ----------------------------------------

            cursor.execute(
                """
                UPDATE storage_locations

                SET
                    occupied = 1,
                    status = 'Occupied'

                WHERE location_id = ?
                """,
                (location_id,)
            )

            # ----------------------------------------
            # Create Storage Mapping
            # ----------------------------------------

            cursor.execute(
                """
                INSERT INTO scrap_storage(

                    scrap_id,
                    location_id

                )

                VALUES (?, ?)
                """,
                (scrap_id, location_id)
            )

            # ----------------------------------------
            # Movement History
            # ----------------------------------------

            cursor.execute(
                """
                INSERT INTO movement_history(

                    scrap_id,
                    from_location,
                    to_location,
                    moved_by,
                    movement_type

                )

                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    scrap_id,
                    None,
                    location_id,
                    "System",
                    "STORE"
                )
            )

            conn.commit()

            print(
                f"Scrap {scrap_id} assigned to Location {location_id}"
            )

            return True

        except Exception as e:

            conn.rollback()

            print("Storage Assignment Error:", e)

            return False

    # =====================================================
    # Close
    # =====================================================

    def close(self):
        self.db.disconnect()
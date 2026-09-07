"""
database_manager.py
Handles all SQLite database operations for ScrapWMS.
"""

import sqlite3
from config import DATABASE_PATH


class DatabaseManager:
    """SQLite Database Manager."""

    def __init__(self):
        self.connection = None
        self.cursor = None

        # Automatically connect when object is created
        self.connect()

    # =====================================================
    # Connect
    # =====================================================

    def connect(self):
     """Connect to the SQLite database."""

     if self.connection:
        return True

     try:
        print(f"📂 Opening database: {DATABASE_PATH.resolve()}")

        self.connection = sqlite3.connect(DATABASE_PATH)
        self.connection.row_factory = sqlite3.Row
        self.cursor = self.connection.cursor()

        print("✅ Connected to database")
        return True

     except sqlite3.Error as e:
        print(f"❌ Database Connection Error: {e}")
        return False

    # =====================================================
    # Disconnect
    # =====================================================

    def disconnect(self):
        """Close database connection."""

        if self.connection:
            self.connection.close()
            self.connection = None
            self.cursor = None

            print("🔒 Database connection closed")

    # =====================================================
    # Fetch All
    # =====================================================

    def fetch_all(self, query, params=()):
        """Execute SELECT query and return all rows."""

        if self.connection is None:
            self.connect()

        self.cursor.execute(query, params)

        return self.cursor.fetchall()

    # =====================================================
    # Fetch One
    # =====================================================

    def fetch_one(self, query, params=()):
        """Execute SELECT query and return one row."""

        if self.connection is None:
            self.connect()

        self.cursor.execute(query, params)

        return self.cursor.fetchone()

    # =====================================================
    # Execute
    # =====================================================

    def execute(self, query, params=()):
        """Execute INSERT, UPDATE or DELETE."""

        if self.connection is None:
            self.connect()

        self.cursor.execute(query, params)
        self.connection.commit()

    # =====================================================
    # Execute Many
    # =====================================================

    def execute_many(self, query, data):
        """Execute multiple INSERT/UPDATE statements."""

        if self.connection is None:
            self.connect()

        self.cursor.executemany(query, data)
        self.connection.commit()
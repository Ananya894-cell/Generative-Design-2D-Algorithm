"""
Storage Table Widget
"""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QTableWidget,
    QTableWidgetItem,
)


class StorageTable(QTableWidget):

    def __init__(self):
        super().__init__()

        self.setColumnCount(5)

        self.setHorizontalHeaderLabels([
            "Rack",
            "Shelf",
            "Bin",
            "Status",
            "Stored Piece"
        ])

        self.verticalHeader().setVisible(False)

        self.setAlternatingRowColors(True)

        self.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )

        self.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )

        self.setSortingEnabled(True)

        self.horizontalHeader().setStretchLastSection(True)

    def load_data(self, locations):

        self.setSortingEnabled(False)

        self.setRowCount(len(locations))

        for row, location in enumerate(locations):

            rack = QTableWidgetItem(location["rack"])
            shelf = QTableWidgetItem(str(location["shelf"]))
            bin_item = QTableWidgetItem(location["bin"])

            status = (
                "🔴 Occupied"
                if location["occupied"]
                else "🟢 Empty"
            )

            status_item = QTableWidgetItem(status)

            piece_item = QTableWidgetItem(location["piece"])

            for item in [rack, shelf, bin_item, status_item, piece_item]:
                item.setTextAlignment(Qt.AlignCenter)

            self.setItem(row, 0, rack)
            self.setItem(row, 1, shelf)
            self.setItem(row, 2, bin_item)
            self.setItem(row, 3, status_item)
            self.setItem(row, 4, piece_item)

        self.resizeColumnsToContents()

        self.setSortingEnabled(True)
from PySide6.QtWidgets import (
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QAbstractItemView
)
from PySide6.QtCore import Qt


class InventoryTable(QTableWidget):

    def __init__(self):
        super().__init__()

        self.setColumnCount(5)

        self.setHorizontalHeaderLabels([
            "Piece Name",
            "Shape",
            "Area (cm²)",
            "Status",
            "Batch"
        ])

        self.horizontalHeader().setSectionResizeMode(
            QHeaderView.Stretch
        )

        self.verticalHeader().setVisible(False)

        self.setAlternatingRowColors(True)

        self.setSortingEnabled(True)

        self.setSelectionBehavior(
            QAbstractItemView.SelectRows
        )

        self.setSelectionMode(
            QAbstractItemView.SingleSelection
        )

        self.setEditTriggers(
            QAbstractItemView.NoEditTriggers
        )

        self.setShowGrid(False)

    def load_data(self, scraps):

        self.setRowCount(len(scraps))

        for row, scrap in enumerate(scraps):

            items = [

                QTableWidgetItem(scrap["piece"]),

                QTableWidgetItem(scrap["shape"]),

                QTableWidgetItem(f"{scrap['area']:.2f}"),

                QTableWidgetItem(f"🟢 {scrap['status']}"),

                QTableWidgetItem(scrap["batch"])

            ]

            for item in items:
                item.setTextAlignment(Qt.AlignCenter)

            for col, item in enumerate(items):
                self.setItem(row, col, item)

        self.resizeRowsToContents()
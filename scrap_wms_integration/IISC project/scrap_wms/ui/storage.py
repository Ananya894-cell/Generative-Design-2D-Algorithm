"""
Storage Page for ScrapWMS
"""

from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
)

try:
    from scrap_wms.ui.widgets.storage_table import StorageTable
    from scrap_wms.ui.widgets.storage_details import StorageDetails
except ImportError:
    from .widgets.storage_table import StorageTable
    from .widgets.storage_details import StorageDetails


class StoragePage(QWidget):

    def __init__(self, storage_service):
        super().__init__()

        self.storage_service = storage_service
        self.locations = []

        # =====================================================
        # Main Layout
        # =====================================================

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(15)

        # =====================================================
        # Toolbar
        # =====================================================

        toolbar = QHBoxLayout()

        self.search = QLineEdit()
        self.search.setPlaceholderText("🔍 Search rack, shelf or bin...")

        self.refresh_btn = QPushButton("🔄 Refresh")

        toolbar.addWidget(self.search)
        toolbar.addWidget(self.refresh_btn)

        main_layout.addLayout(toolbar)

        # =====================================================
        # Workspace
        # =====================================================

        workspace = QHBoxLayout()
        workspace.setSpacing(15)

        self.table = StorageTable()
        self.details = StorageDetails()

        workspace.addWidget(self.table, 7)
        workspace.addWidget(self.details, 3)

        main_layout.addLayout(workspace)

        # =====================================================
        # Load Data
        # =====================================================

        self.load_locations()

        # =====================================================
        # Signals
        # =====================================================

        self.table.itemSelectionChanged.connect(
            self.show_selected_location
        )

        self.search.textChanged.connect(
            self.filter_locations
        )

        self.refresh_btn.clicked.connect(
            self.load_locations
        )

    # =====================================================
    # Load Locations
    # =====================================================

    def load_locations(self):

        self.locations = self.storage_service.get_all_locations()

        self.table.load_data(self.locations)

        if self.table.rowCount() > 0:
            self.table.selectRow(0)

    # =====================================================
    # Show Selected Location
    # =====================================================

    def show_selected_location(self):

        row = self.table.currentRow()

        if row < 0:
            return

        if row >= len(self.locations):
            return

        self.details.display_location(
            self.locations[row]
        )

    # =====================================================
    # Search
    # =====================================================

    def filter_locations(self, text):

        text = text.lower()

        for row in range(self.table.rowCount()):

            rack = self.table.item(row, 0).text().lower()
            shelf = self.table.item(row, 1).text().lower()
            bin_no = self.table.item(row, 2).text().lower()

            visible = (
                text in rack or
                text in shelf or
                text in bin_no
            )

            self.table.setRowHidden(
                row,
                not visible
            )
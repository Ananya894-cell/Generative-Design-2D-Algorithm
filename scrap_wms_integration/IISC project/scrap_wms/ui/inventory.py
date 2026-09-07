"""
Inventory Page for ScrapWMS
"""

from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QMessageBox,
)

from services.storage_service import StorageService

from ui.widgets.inventory_table import InventoryTable
from ui.widgets.details_panel import DetailsPanel
from ui.dialogs.assign_storage_dialog import AssignStorageDialog


class InventoryPage(QWidget):

    def __init__(
        self,
        inventory_service,
        storage_service,
        storage_page
    ):
        super().__init__()

        self.inventory_service = inventory_service
        self.storage_service = storage_service
        self.storage_page = storage_page

        self.scraps = []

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
        self.search.setPlaceholderText("🔍 Search inventory...")

        self.refresh_btn = QPushButton("🔄 Refresh")
        self.export_btn = QPushButton("📤 Export")

        toolbar.addWidget(self.search)
        toolbar.addWidget(self.refresh_btn)
        toolbar.addWidget(self.export_btn)

        main_layout.addLayout(toolbar)

        # =====================================================
        # Workspace
        # =====================================================

        workspace = QHBoxLayout()
        workspace.setSpacing(15)

        self.table = InventoryTable()
        self.details = DetailsPanel()

        workspace.addWidget(self.table, 7)
        workspace.addWidget(self.details, 3)

        main_layout.addLayout(workspace)

        # =====================================================
        # Load Inventory
        # =====================================================

        self.load_inventory()

        # =====================================================
        # Signals
        # =====================================================

        self.table.itemSelectionChanged.connect(
            self.show_selected_scrap
        )

        self.search.textChanged.connect(
            self.filter_inventory
        )

        self.refresh_btn.clicked.connect(
            self.load_inventory
        )

        self.details.assign_storage_clicked.connect(
            self.assign_storage
        )

    # =====================================================
    # Load Inventory
    # =====================================================

    def load_inventory(self):

        self.scraps = self.inventory_service.get_all_scraps()

        self.table.load_data(self.scraps)

        if self.table.rowCount() > 0:
            self.table.selectRow(0)

    # =====================================================
    # Show Selected Scrap
    # =====================================================

    def show_selected_scrap(self):

        row = self.table.currentRow()

        if row < 0:
            return

        if row >= len(self.scraps):
            return

        scrap = self.scraps[row]

        self.details.display_scrap(scrap)

    # =====================================================
    # Filter Inventory
    # =====================================================

    def filter_inventory(self, text):

        text = text.lower()

        for row in range(self.table.rowCount()):

            piece = self.table.item(row, 0).text().lower()
            shape = self.table.item(row, 1).text().lower()

            visible = (
                text in piece or
                text in shape
            )

            self.table.setRowHidden(
                row,
                not visible
            )

    # =====================================================
    # Assign Storage
    # =====================================================

    def assign_storage(self, scrap):

        dialog = AssignStorageDialog(
            self.storage_service
        )

        if dialog.exec():

            location_id = dialog.selected_location

            success = self.storage_service.assign_storage(
                scrap["scrap_id"],
                location_id
            )

            if success:

                QMessageBox.information(
                    self,
                    "Success",
                    "Scrap assigned successfully."
                )

                self.load_inventory()

                self.storage_page.load_locations()

            else:

                QMessageBox.critical(
                    self,
                    "Error",
                    "Unable to assign storage."
                )
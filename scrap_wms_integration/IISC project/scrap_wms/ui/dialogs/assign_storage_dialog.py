from PySide6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QLabel,
    QComboBox,
    QPushButton,
    QHBoxLayout,
    QMessageBox
)


class AssignStorageDialog(QDialog):

    def __init__(self, storage_service):
        super().__init__()

        self.storage_service = storage_service
        self.selected_location = None

        self.setWindowTitle("Assign Storage")
        self.setMinimumWidth(350)

        layout = QVBoxLayout(self)

        title = QLabel("Select Storage Location")
        title.setStyleSheet("""
            font-size:18px;
            font-weight:bold;
        """)
        layout.addWidget(title)

        layout.addWidget(QLabel("Available Locations"))

        self.location_combo = QComboBox()

        self.locations = self.storage_service.get_available_locations()

        for loc in self.locations:

            display = (
                f"Rack {loc['rack']}   "
                f"Shelf {loc['shelf']}   "
                f"Bin {loc['bin']}"
            )

            self.location_combo.addItem(
                display,
                loc["location_id"]
            )

        layout.addWidget(self.location_combo)

        buttons = QHBoxLayout()

        cancel_btn = QPushButton("Cancel")
        assign_btn = QPushButton("Assign")

        cancel_btn.clicked.connect(self.reject)
        assign_btn.clicked.connect(self.assign_location)

        buttons.addWidget(cancel_btn)
        buttons.addWidget(assign_btn)

        layout.addLayout(buttons)

    def assign_location(self):

        if self.location_combo.count() == 0:

            QMessageBox.warning(
                self,
                "Storage Full",
                "No empty storage locations available."
            )

            return

        self.selected_location = self.location_combo.currentData()

        self.accept()
"""
Main Window for ScrapWMS
"""

from PySide6.QtWidgets import (
    QMainWindow,
    QWidget,
    QHBoxLayout,
    QVBoxLayout,
    QPushButton,
    QLabel,
    QStackedWidget,
)

from services.inventory_service import InventoryService
from services.storage_service import StorageService

from ui.dashboard import DashboardPage
from ui.inventory import InventoryPage
from ui.storage import StoragePage


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        # -----------------------------
        # Services
        # -----------------------------
        self.inventory_service = InventoryService()
        self.storage_service = StorageService()

        # -----------------------------
        # Window
        # -----------------------------
        self.setWindowTitle("ScrapWMS")
        self.resize(1100, 700)

        # -----------------------------
        # Build UI
        # -----------------------------
        self.setup_ui()

    def setup_ui(self):

        # -----------------------------
        # Central Widget
        # -----------------------------
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QHBoxLayout(central_widget)

        # -----------------------------
        # Sidebar
        # -----------------------------
        sidebar = QVBoxLayout()

        title = QLabel("ScrapWMS")
        title.setStyleSheet("""
            font-size: 24px;
            font-weight: bold;
            padding: 15px;
        """)

        dashboard_btn = QPushButton("🏠 Dashboard")
        inventory_btn = QPushButton("📦 Inventory")
        storage_btn = QPushButton("🏷 Storage")
        movement_btn = QPushButton("📋 Movements")
        settings_btn = QPushButton("⚙ Settings")

        sidebar.addWidget(title)
        sidebar.addSpacing(20)

        sidebar.addWidget(dashboard_btn)
        sidebar.addWidget(inventory_btn)
        sidebar.addWidget(storage_btn)
        sidebar.addWidget(movement_btn)
        sidebar.addWidget(settings_btn)

        sidebar.addStretch()

        # -----------------------------
        # Pages
        # -----------------------------
        self.pages = QStackedWidget()

        self.dashboard_page = DashboardPage()
        self.storage_page = StoragePage(self.storage_service)

        self.inventory_page = InventoryPage(
        inventory_service=self.inventory_service,
        storage_service=self.storage_service,
        storage_page=self.storage_page
    )

        self.pages.addWidget(self.dashboard_page)
        self.pages.addWidget(self.inventory_page)
        self.pages.addWidget(self.storage_page)

        # -----------------------------
        # Navigation
        # -----------------------------
        dashboard_btn.clicked.connect(
            lambda: self.pages.setCurrentWidget(self.dashboard_page)
        )

        inventory_btn.clicked.connect(
            lambda: self.pages.setCurrentWidget(self.inventory_page)
        )
        storage_btn.clicked.connect(
        lambda: self.pages.setCurrentWidget(self.storage_page)
        )

        # -----------------------------
        # Main Layout
        # -----------------------------
        main_layout.addLayout(sidebar, 1)
        main_layout.addWidget(self.pages, 4)

    def closeEvent(self, event):
        """
        Close database connections when application exits.
        """

        self.inventory_service.close()
        self.storage_service.close()

        event.accept()
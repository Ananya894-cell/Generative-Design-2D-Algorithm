from PySide6.QtWidgets import (
    QWidget,
    QLabel,
    QVBoxLayout,
    QHBoxLayout
)

from services.dashboard_service import DashboardService
from ui.widgets.stat_card import StatCard


class DashboardPage(QWidget):

    def __init__(self):
        super().__init__()

        self.dashboard_service = DashboardService()

        stats = self.dashboard_service.get_dashboard_stats()

        main_layout = QVBoxLayout(self)

        title = QLabel("Dashboard")
        title.setStyleSheet("""
            font-size:30px;
            font-weight:bold;
            padding:10px;
        """)

        main_layout.addWidget(title)

        cards = QHBoxLayout()

        cards.addWidget(
            StatCard(
                "Total Pieces",
                stats["total_scraps"]
            )
        )

        cards.addWidget(
            StatCard(
                "Available",
                stats["available"]
            )
        )

        cards.addWidget(
            StatCard(
                "Batches",
                stats["batches"]
            )
        )

        cards.addWidget(
            StatCard(
                "Shape Types",
                stats["shapes"]
            )
        )

        main_layout.addLayout(cards)
        main_layout.addStretch()
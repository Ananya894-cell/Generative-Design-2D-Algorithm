from PySide6.QtWidgets import (
    QFrame,
    QLabel,
    QVBoxLayout
)
from PySide6.QtCore import Qt


class StatCard(QFrame):
    """
    Reusable dashboard statistic card.
    """

    def __init__(self, title, value):
        super().__init__()

        self.setFixedHeight(130)

        self.setStyleSheet("""
            QFrame {
                background: white;
                border: 1px solid #d9d9d9;
                border-radius: 12px;
            }

            QLabel#title {
                font-size: 14px;
                color: #666;
                font-weight: bold;
            }

            QLabel#value {
                font-size: 34px;
                font-weight: bold;
                color: #1565C0;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 15, 20, 15)

        title_label = QLabel(title)
        title_label.setObjectName("title")

        value_label = QLabel(str(value))
        value_label.setObjectName("value")
        value_label.setAlignment(Qt.AlignCenter)

        layout.addWidget(title_label)
        layout.addStretch()
        layout.addWidget(value_label)
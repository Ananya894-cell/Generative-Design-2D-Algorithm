import os

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QLabel,
    QVBoxLayout,
)


class StorageDetails(QFrame):

    def __init__(self):
        super().__init__()

        self.setMinimumWidth(340)

        self.setStyleSheet("""
            QFrame{
                background:white;
                border:1px solid #d9d9d9;
                border-radius:10px;
            }
        """)

        layout = QVBoxLayout(self)

        title = QLabel("Storage Details")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("""
            font-size:22px;
            font-weight:bold;
        """)

        layout.addWidget(title)

        # -----------------------------
        # Image Preview
        # -----------------------------

        self.image = QLabel("No Scrap Stored")
        self.image.setAlignment(Qt.AlignCenter)
        self.image.setFixedHeight(260)

        self.image.setStyleSheet("""
            border:1px dashed gray;
            border-radius:8px;
            background:white;
        """)

        layout.addWidget(self.image)

        # -----------------------------
        # Information
        # -----------------------------

        self.info = QLabel("Select a storage location.")
        self.info.setAlignment(Qt.AlignTop)

        self.info.setStyleSheet("""
            font-size:13px;
            padding:10px;
        """)

        layout.addWidget(self.info)

        layout.addStretch()

    # =====================================================
    # Display Selected Location
    # =====================================================

    def display_location(self, location):

        image_path = location.get("image")

        if image_path:

            image_path = os.path.normpath(
                os.path.join("..", image_path)
            )

            if os.path.exists(image_path):

                pixmap = QPixmap(image_path)

                pixmap = pixmap.scaled(
                    280,
                    240,
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation
                )

                self.image.setPixmap(pixmap)

            else:

                self.image.clear()
                self.image.setText("Image not found")

        else:

            self.image.clear()
            self.image.setText("No Scrap Stored")

        status = (
            "🔴 Occupied"
            if location["occupied"]
            else "🟢 Empty"
        )

        self.info.setText(f"""
<b>Rack</b><br>
{location['rack']}<br><br>

<b>Shelf</b><br>
{location['shelf']}<br><br>

<b>Bin</b><br>
{location['bin']}<br><br>

<b>Status</b><br>
{status}<br><br>

<b>Stored Piece</b><br>
{location['piece']}<br><br>

<b>Shape</b><br>
{location['shape']}
""")
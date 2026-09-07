import os

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap

from PySide6.QtWidgets import (
    QFrame,
    QLabel,
    QVBoxLayout,
    QPushButton
)


class DetailsPanel(QFrame):

    # Signal emitted when Assign Storage button is clicked
    assign_storage_clicked = Signal(dict)

    def __init__(self):
        super().__init__()

        self.current_scrap = None

        self.setMinimumWidth(340)

        self.setStyleSheet("""
            QFrame{
                background:white;
                border:1px solid #d9d9d9;
                border-radius:10px;
            }

            QPushButton{
                background:#2d89ef;
                color:white;
                border:none;
                border-radius:8px;
                padding:10px;
                font-size:14px;
                font-weight:bold;
            }

            QPushButton:hover{
                background:#1f6fd1;
            }

            QPushButton:disabled{
                background:#cccccc;
                color:#666666;
            }
        """)

        layout = QVBoxLayout(self)

        # -------------------------------------------------
        # Title
        # -------------------------------------------------

        title = QLabel("Piece Details")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("""
            font-size:22px;
            font-weight:bold;
            border:none;
        """)

        layout.addWidget(title)

        # -------------------------------------------------
        # Image Preview
        # -------------------------------------------------

        self.image = QLabel("No Image")
        self.image.setAlignment(Qt.AlignCenter)
        self.image.setFixedHeight(260)

        self.image.setStyleSheet("""
            border:1px dashed gray;
            border-radius:8px;
            background:white;
        """)

        layout.addWidget(self.image)

        # -------------------------------------------------
        # Information
        # -------------------------------------------------

        self.info = QLabel("Select a scrap piece.")
        self.info.setAlignment(Qt.AlignTop)

        self.info.setStyleSheet("""
            font-size:13px;
            padding:10px;
            border:none;
        """)

        layout.addWidget(self.info)

        # -------------------------------------------------
        # Assign Storage Button
        # -------------------------------------------------

        self.assign_btn = QPushButton("📦 Assign Storage")
        self.assign_btn.setMinimumHeight(42)
        self.assign_btn.setEnabled(False)

        self.assign_btn.clicked.connect(
            self.emit_assign_signal
        )

        layout.addWidget(self.assign_btn)

        layout.addStretch()

    # =====================================================
    # Display Selected Scrap
    # =====================================================

    def display_scrap(self, scrap):

        self.current_scrap = scrap

        # -----------------------------
        # Image
        # -----------------------------

        image_path = scrap.get("image")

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
                self.image.setText("")

            else:

                self.image.setPixmap(QPixmap())
                self.image.setText("Image not found")

        else:

            self.image.setPixmap(QPixmap())
            self.image.setText("No Image")

        # -----------------------------
        # Details
        # -----------------------------

        self.info.setText(f"""
<b>Piece Name</b><br>
{scrap['piece']}<br><br>

<b>Shape</b><br>
{scrap['shape']}<br><br>

<b>Area</b><br>
{scrap['area']} cm²<br><br>

<b>Status</b><br>
🟢 {scrap['status']}<br><br>

<b>Batch</b><br>
{scrap['batch']}
""")

        # -----------------------------
        # Enable / Disable Button
        # -----------------------------

        status = str(scrap.get("status", "")).lower()

        if status == "available":
            self.assign_btn.setEnabled(True)
        else:
            self.assign_btn.setEnabled(False)

    # =====================================================
    # Emit Assign Storage Signal
    # =====================================================

    def emit_assign_signal(self):

        if self.current_scrap is not None:
            self.assign_storage_clicked.emit(
                self.current_scrap
            )
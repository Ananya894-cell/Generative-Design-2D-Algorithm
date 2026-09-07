"""
Main entry point for ScrapWMS
"""

import sys

from PySide6.QtWidgets import QApplication

from ui.main_window import MainWindow
from theme import APP_STYLE


def main():

    app = QApplication(sys.argv)

    # Apply global stylesheet
    app.setStyleSheet(APP_STYLE)

    window = MainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
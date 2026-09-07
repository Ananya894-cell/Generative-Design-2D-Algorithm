APP_STYLE = """
/* ===========================
   Main Window
=========================== */

QMainWindow,
QWidget {
    background-color: #F5F7FA;
    font-family: Segoe UI;
    font-size: 10pt;
}

/* ===========================
   Sidebar Buttons
=========================== */

QPushButton {
    background: white;
    border: 1px solid #D9D9D9;
    border-radius: 8px;
    padding: 10px;
    text-align: left;
}

QPushButton:hover {
    background: #EAF3FF;
    border: 1px solid #1976D2;
}

QPushButton:pressed {
    background: #D7E9FF;
}

/* ===========================
   Tables
=========================== */

QTableWidget {
    background: white;
    border: 1px solid #D9D9D9;
    border-radius: 10px;
    gridline-color: #E5E5E5;
    alternate-background-color: #F8F9FB;
}

QHeaderView::section {
    background: #1565C0;
    color: white;
    padding: 8px;
    border: none;
    font-weight: bold;
}

QTableWidget::item:selected {
    background: #D6E9FF;
    color: black;
}

/* ===========================
   Search Bar
=========================== */

QLineEdit {
    background: white;
    border: 1px solid #D0D0D0;
    border-radius: 8px;
    padding: 8px;
}

/* ===========================
   Labels
=========================== */

QLabel {
    color: #222;
}
"""

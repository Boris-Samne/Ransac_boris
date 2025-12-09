# Main entry point for RANSAC project
# main.py
import sys
from PyQt5 import QtWidgets
from ui.tabs import MainTabs

def main():
    app = QtWidgets.QApplication(sys.argv)
    win = MainTabs()
    win.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()

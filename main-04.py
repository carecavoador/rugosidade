import sys
import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import shannon_entropy
from numpy.fft import fft2, fftshift
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QPushButton, QLabel,
    QFileDialog, QVBoxLayout, QHBoxLayout, QTableWidget,
    QTableWidgetItem, QMessageBox, QTabWidget
)
from PyQt6.QtGui import QPixmap
from PyQt6.QtCore import Qt

# =========================
# Funções de análise
# =========================

def preprocess_image(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Erro ao carregar imagem: {path}")
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    return img


def gray_statistics(img):
    return np.mean(img), np.std(img)


def glcm_features(img):
    glcm = graycomatrix(
        img,
        distances=[1],
        angles=[0],
        levels=256,
        symmetric=True,
        normed=True
    )
    contrast = graycoprops(glcm, 'contrast')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    return contrast, homogeneity, energy


def fft_high_frequency_energy(img):
    f = fft2(img)
    fshift = fftshift(f)
    magnitude = np.abs(fshift)

    h, w = img.shape
    cy, cx = h // 2, w // 2
    radius = min(cx, cy) * 0.1

    y, x = np.ogrid[:h, :w]
    mask = np.sqrt((x - cx)**2 + (y - cy)**2) > radius

    return np.mean(magnitude[mask])


def analyze_surface(image_path):
    img = preprocess_image(image_path)

    mean, std = gray_statistics(img)
    entropy = shannon_entropy(img)
    contrast, homogeneity, energy = glcm_features(img)
    hf_energy = fft_high_frequency_energy(img)

    irt = std + entropy + contrast + hf_energy

    return [
        mean, std, entropy, contrast, homogeneity, energy, hf_energy, irt
    ]


# =========================
# Interface gráfica
# =========================

class ImageTab(QWidget):
    def __init__(self, image_path):
        super().__init__()
        self.image_path = image_path
        self.layout = QVBoxLayout()
        self.setLayout(self.layout)

        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.layout.addWidget(self.image_label)

        self.show_preview()

    def show_preview(self):
        pixmap = QPixmap(self.image_path)
        pixmap = pixmap.scaled(
            600, 400,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        self.image_label.setPixmap(pixmap)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Analisador de Rugosidade Textural")
        self.resize(1300, 750)

        main_widget = QWidget()
        self.setCentralWidget(main_widget)

        layout = QVBoxLayout()
        main_widget.setLayout(layout)

        self.btn_load = QPushButton("Carregar imagens")
        self.btn_load.clicked.connect(self.load_images)
        layout.addWidget(self.btn_load)

        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 3)

        # Tabela global de resultados
        self.table = QTableWidget()
        layout.addWidget(self.table, 2)

        self.headers = [
            "Amostra", "Média", "Desvio Padrão", "Entropia",
            "GLCM Contraste", "GLCM Homogeneidade",
            "GLCM Energia", "FFT Alta Freq.", "IRT"
        ]

    def load_images(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Selecionar imagens", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif)"
        )

        if not files:
            return

        self.tabs.clear()
        self.table.setRowCount(0)
        self.table.setColumnCount(len(self.headers))
        self.table.setHorizontalHeaderLabels(self.headers)

        results = []

        for row, path in enumerate(files):
            tab = ImageTab(path)
            filename = path.split("/")[-1]
            self.tabs.addTab(tab, filename)

            metrics = analyze_surface(path)
            results.append([filename] + metrics)

            self.table.insertRow(row)
            self.table.setItem(row, 0, QTableWidgetItem(filename))
            for col, value in enumerate(metrics, start=1):
                self.table.setItem(row, col, QTableWidgetItem(f"{value:.4f}"))

        df = pd.DataFrame(results, columns=self.headers)
        df.to_csv("resultado_rugosidade_gui.csv", index=False)

        QMessageBox.information(self, "Concluído", "Análise concluída!\nResultados salvos em resultado_rugosidade_gui.csv")


# =========================
# Execução
# =========================

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
# =========================

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())

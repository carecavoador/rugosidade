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
    QTableWidgetItem, QMessageBox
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

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Analisador de Rugosidade Textural")
        self.resize(1100, 600)

        self.images = []

        main_widget = QWidget()
        self.setCentralWidget(main_widget)

        layout = QHBoxLayout()
        main_widget.setLayout(layout)

        # Painel esquerdo
        left_layout = QVBoxLayout()
        layout.addLayout(left_layout, 1)

        self.btn_load = QPushButton("Carregar imagens")
        self.btn_load.clicked.connect(self.load_images)
        left_layout.addWidget(self.btn_load)

        self.btn_analyze = QPushButton("Analisar")
        self.btn_analyze.clicked.connect(self.analyze_images)
        left_layout.addWidget(self.btn_analyze)

        self.image_label = QLabel("Pré-visualização")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setFixedHeight(350)
        left_layout.addWidget(self.image_label)

        # Tabela de resultados
        self.table = QTableWidget()
        layout.addWidget(self.table, 2)

        self.headers = [
            "Imagem", "Média", "Desvio Padrão", "Entropia",
            "GLCM Contraste", "GLCM Homogeneidade",
            "GLCM Energia", "FFT Alta Freq.", "IRT"
        ]

    def load_images(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Selecionar imagens", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif)"
        )
        if files:
            self.images = files
            self.show_preview(files[0])

    def show_preview(self, path):
        pixmap = QPixmap(path)
        pixmap = pixmap.scaled(
            self.image_label.width(),
            self.image_label.height(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        self.image_label.setPixmap(pixmap)

    def analyze_images(self):
        if not self.images:
            QMessageBox.warning(self, "Aviso", "Nenhuma imagem carregada")
            return

        self.table.setRowCount(len(self.images))
        self.table.setColumnCount(len(self.headers))
        self.table.setHorizontalHeaderLabels(self.headers)

        results = []

        for row, img_path in enumerate(self.images):
            try:
                metrics = analyze_surface(img_path)
            except Exception as e:
                QMessageBox.critical(self, "Erro", str(e))
                return

            filename = img_path.split("/")[-1]
            self.table.setItem(row, 0, QTableWidgetItem(filename))

            for col, value in enumerate(metrics, start=1):
                self.table.setItem(row, col, QTableWidgetItem(f"{value:.4f}"))

            results.append([filename] + metrics)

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

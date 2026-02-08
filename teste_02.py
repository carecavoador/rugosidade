import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import shannon_entropy
from numpy.fft import fft2, fftshift

# =========================
# Funções de métricas
# =========================

def preprocess_image(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Erro ao carregar imagem: {path}")
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    return img


def gray_statistics(img):
    mean = np.mean(img)
    std = np.std(img)
    return mean, std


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
    center_y, center_x = h // 2, w // 2
    radius = min(center_x, center_y) * 0.1

    y, x = np.ogrid[:h, :w]
    mask = np.sqrt((x - center_x)**2 + (y - center_y)**2) > radius

    high_freq_energy = np.mean(magnitude[mask])
    return high_freq_energy


# =========================
# Análise principal
# =========================

def analyze_surface(image_path):
    img = preprocess_image(image_path)

    mean, std = gray_statistics(img)
    entropy = shannon_entropy(img)
    contrast, homogeneity, energy = glcm_features(img)
    hf_energy = fft_high_frequency_energy(img)

    return {
        "Imagem": image_path,
        "Média Cinza": mean,
        "Desvio Padrão": std,
        "Entropia": entropy,
        "GLCM Contraste": contrast,
        "GLCM Homogeneidade": homogeneity,
        "GLCM Energia": energy,
        "FFT Alta Frequência": hf_energy
    }


# =========================
# Execução
# =========================

images = [
    "sample-images/XPM.jpeg",
    "sample-images/XPM-02.jpeg",
    "sample-images/MVP-01.jpeg",
    "sample-images/MVP-02.jpeg",
]

results = []

for img_path in images:
    results.append(analyze_surface(img_path))

df = pd.DataFrame(results)

# Índice de Rugosidade Textural (IRT)
df["IRT"] = (
    df["Desvio Padrão"] +
    df["Entropia"] +
    df["GLCM Contraste"] +
    df["FFT Alta Frequência"]
)

print("\nResultados da análise de rugosidade:\n")
print(df)

# Salvar resultados
df.to_csv("resultado_rugosidade.csv", index=False)

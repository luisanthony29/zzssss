# ============================================================
# TEMA 3: Clasificacion de Imagenes
# Subtema 3.1: Clasificador de Digitos Manuscritos
# VERSION 2 - Dataset Local | Ejecutar en SPYDER
# ============================================================

# BLOQUE 1: IMPORTAR LIBRERIAS
import os
import numpy as np
import matplotlib.pyplot as plt
import cv2
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("Librerias importadas correctamente")

# BLOQUE 2: CONFIGURACION DE RUTA LOCAL
RUTA_DATASET = r"C:\Users\User\Desktop\Dataset_Local"
TAMANIO_IMAGEN = (28, 28)

print("Ruta del dataset : " + RUTA_DATASET)
print("Tamanio de imagen: 28x28")

# BLOQUE 3: CARGA Y PROCESAMIENTO DE IMAGENES
imagenes = []
etiquetas = []

print("\nCargando imagenes desde carpetas locales...\n")

for digito in range(10):
    ruta_carpeta = os.path.join(RUTA_DATASET, str(digito))

    if not os.path.exists(ruta_carpeta):
        print("  Carpeta " + str(digito) + " NO encontrada")
        continue

    archivos = [f for f in os.listdir(ruta_carpeta)
                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]

    print("  Carpeta " + str(digito) + ": " + str(len(archivos)) + " imagen(es)")

    for archivo in archivos:
        ruta_imagen = os.path.join(ruta_carpeta, archivo)
        imagen = cv2.imread(ruta_imagen)

        if imagen is None:
            print("     No se pudo leer: " + archivo)
            continue

        imagen_gris  = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
        imagen_redim = cv2.resize(imagen_gris, TAMANIO_IMAGEN)
        imagen_norm  = imagen_redim / 255.0
        vector       = imagen_norm.flatten()

        imagenes.append(vector)
        etiquetas.append(digito)
        print("     Cargada: " + archivo)

X = np.array(imagenes)
y = np.array(etiquetas)

print("\nTotal imagenes cargadas: " + str(len(X)))
print("Clases encontradas     : " + str(np.unique(y)))

# BLOQUE 4: VISUALIZAR IMAGENES CARGADAS
num_mostrar = min(len(X), 10)
fig, axes = plt.subplots(2, 5, figsize=(14, 5))
fig.suptitle("Imagenes del Dataset Local", fontsize=13, fontweight='bold')

for i, ax in enumerate(axes.flat):
    if i < num_mostrar:
        ax.imshow(X[i].reshape(28, 28), cmap='gray')
        ax.set_title("Etiqueta: " + str(y[i]), fontsize=10)
    ax.axis('off')

plt.tight_layout()
plt.show()

# BLOQUE 5: DIVISION ENTRENAMIENTO / PRUEBA
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nEntrenamiento: " + str(len(X_train)) + " imagenes")
print("Prueba       : " + str(len(X_test))  + " imagenes")

# BLOQUE 6: ESCALADO DE DATOS
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

print("\nEscalado aplicado correctamente")

# BLOQUE 7: ENTRENAR MODELO SVM
print("\nEntrenando modelo SVM...")

modelo = SVC(kernel='rbf', C=10, gamma='scale', random_state=42)
modelo.fit(X_train, y_train)

print("Modelo entrenado correctamente")

# BLOQUE 8: EVALUAR EL MODELO
y_pred   = modelo.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\n" + "="*45)
print("      RESULTADOS DE CLASIFICACION")
print("="*45)
print("Precision obtenida: " + str(round(accuracy * 100, 2)) + "%")
print("\nReporte detallado:")
print(classification_report(y_test, y_pred, zero_division=0))

# BLOQUE 9: MATRIZ DE CONFUSION
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=np.unique(y),
            yticklabels=np.unique(y))
plt.title('Matriz de Confusion - Dataset Local', fontsize=13, fontweight='bold')
plt.xlabel('Prediccion')
plt.ylabel('Valor Real')
plt.tight_layout()
plt.show()

# BLOQUE 10: RESUMEN FINAL
print("\n" + "="*45)
print("           RESUMEN FINAL")
print("="*45)
print("Total imagenes usadas  : " + str(len(X)))
print("Imagenes entrenamiento : " + str(len(X_train)))
print("Imagenes de prueba     : " + str(len(X_test)))
print("Precision del modelo   : " + str(round(accuracy * 100, 2)) + "%")
print("="*45)
print("\nProceso finalizado exitosamente!") 

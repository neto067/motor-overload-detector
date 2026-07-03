from sklearn.svm import SVC
import numpy as np
import os
import matplotlib.pyplot as plt
from PIL import Image
from skimage import data
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import confusion_matrix

pasta_carregado = "data/Bases_Img_Termica_Motor/Treino_H_F/"
pasta_normal = "data/Bases_Img_Termica_Motor/Treino_H_M/"

vetores_carregado = []
vetores_normal = []

for arquivo_carregado in os.listdir(pasta_carregado):
  caminho_carregado = os.path.join(pasta_carregado, arquivo_carregado)
  img_carregado = Image.open(caminho_carregado)
  img_array_carregado = np.array(img_carregado)

  vetor_carregado = img_array_carregado.flatten()
  vetores_carregado.append(vetor_carregado)

vetores_carregado = np.array(vetores_carregado)

for arquivo_normal in os.listdir(pasta_normal):
  caminho_normal = os.path.join(pasta_normal, arquivo_normal)
  img_normal = Image.open(caminho_normal)
  img_array_normal = np.array(img_normal)

  vetor_normal = img_array_normal.flatten()
  vetores_normal.append(vetor_normal)

vetores_normal = np.array(vetores_normal)

rotulos_f = np.zeros(len(vetores_carregado), dtype=int)
rotulos_m = np.ones(len(vetores_normal), dtype=int)

X = np.vstack((vetores_carregado, vetores_normal))
y = np.concatenate((rotulos_f, rotulos_m))

svm = SVC(kernel='poly', C = 100, coef0 = 2, degree = 2, gamma = 'auto')
svm.fit(X, y)

# Pasta de teste
pasta_teste_carregado = "data/Bases_Img_Termica_Motor/Teste_H_F"
pasta_teste_normal = "data/Bases_Img_Termica_Motor/Teste_H_M"

# Contadores para o primeiro SVM
qtd_sobrecarregado = 0
qtd_normal = 0

for arquivo in os.listdir(pasta_teste_carregado):

        caminho = os.path.join(pasta_teste_carregado, arquivo)

        # Abre a imagem
        img = Image.open(caminho)
        img_array = np.array(img)

        # Vetoriza
        vetor_teste_carregado = img_array.flatten()

        # ---------- SVM 1 ----------
        classe = svm.predict([vetor_teste_carregado])

        if classe[0] == 0:
            qtd_sobrecarregado += 1
        else:
            qtd_normal += 1


print("===== Resultado Sobrecarga SVM =====")
print("Sobrecarregado:", qtd_sobrecarregado)
print("Normal:", qtd_normal)


qtd_sobrecarregado = 0
qtd_normal = 0


for arquivo in os.listdir(pasta_teste_normal):

        caminho = os.path.join(pasta_teste_normal, arquivo)

        # Abre a imagem
        img = Image.open(caminho)
        img_array = np.array(img)

        # Vetoriza
        vetor_teste_normal = img_array.flatten()

        # ---------- SVM 1 ----------
        classe = svm.predict([vetor_teste_normal])

        if classe[0] == 0:
            qtd_sobrecarregado += 1
        else:
            qtd_normal += 1


print("===== Resultado Minimo SVM =====")
print("Sobrecarregado:", qtd_sobrecarregado)
print("Normal:", qtd_normal)

# ===== MATRIZ DE CONFUSÃO =====

y_true = []
y_pred_svm = []

# Imagens Sobrecarregadas (classe 0)
for arquivo in os.listdir(pasta_teste_carregado):

    caminho = os.path.join(pasta_teste_carregado, arquivo)

    img = Image.open(caminho)
    vetor = np.array(img).flatten()

    y_true.append(0)
    y_pred_svm.append(svm.predict([vetor])[0])

# Imagens Normais (classe 1)
for arquivo in os.listdir(pasta_teste_normal):

    caminho = os.path.join(pasta_teste_normal, arquivo)

    img = Image.open(caminho)
    vetor = np.array(img).flatten()

    y_true.append(1)
    y_pred_svm.append(svm.predict([vetor])[0])

cm_svm = confusion_matrix(y_true, y_pred_svm)

print("\n===== MATRIZ DE CONFUSÃO =====")
print(cm_svm)
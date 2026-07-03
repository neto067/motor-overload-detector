import numpy as np
import os
import matplotlib.pyplot as plt
from PIL import Image
from skimage import data
from sklearn.neighbors import KNeighborsClassifier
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


# Melhor acurácia: 0.8822660098522167
knn = KNeighborsClassifier(n_neighbors = 7)
knn.fit(X, y)


# Pasta de teste
pasta_teste_carregado = "data/Bases_Img_Termica_Motor/Teste_H_F"
pasta_teste = "data/Bases_Img_Termica_Motor/Teste_H_M" 

# Contadores para o primeiro KNN
qtd_sobrecarregado = 0
qtd_normal = 0

qtd_sobrecarregado_2 = 0
qtd_normal_2 = 0

for arquivo in os.listdir(pasta_teste):

        caminho_teste = os.path.join(pasta_teste, arquivo)

        img_teste = Image.open(caminho_teste)
        img_array_teste = np.array(img_teste)

        vetor_teste_normal = img_array_teste.flatten()

        # ---------- KNN ----------
        classe_teste = knn.predict([vetor_teste_normal])

        if classe_teste[0] == 0:
            qtd_sobrecarregado += 1
        else:
            qtd_normal += 1

for arquivo_carregado in os.listdir(pasta_teste_carregado):

        caminho = os.path.join(pasta_teste_carregado, arquivo_carregado)

        img = Image.open(caminho)
        img_array = np.array(img)

        vetor_teste = img_array.flatten()

        # ---------- KNN ----------
        classe = knn.predict([vetor_teste])

        if classe[0] == 0:
            qtd_sobrecarregado_2 += 1
        else:
            qtd_normal_2 += 1



print("===== Resultado KNN (Sobrecarregado) =====")
print("Sobrecarregado:", qtd_sobrecarregado_2)
print("Normal:", qtd_normal_2)

print()

print("===== Resultado KNN (Normal) =====")
print("Sobrecarregado:", qtd_sobrecarregado)
print("Normal:", qtd_normal)

# ===== MATRIZ DE CONFUSÃO =====

y_true = []
y_pred_knn = []

# Imagens Sobrecarregadas (classe 0)
for arquivo in os.listdir(pasta_teste_carregado):

    caminho = os.path.join(pasta_teste_carregado, arquivo)

    img = Image.open(caminho)
    vetor = np.array(img).flatten()

    y_true.append(0)
    y_pred_knn.append(knn.predict([vetor])[0])

# Imagens Normais (classe 1)
for arquivo in os.listdir(pasta_teste):

    caminho = os.path.join(pasta_teste, arquivo)

    img = Image.open(caminho)
    vetor = np.array(img).flatten()

    y_true.append(1)
    y_pred_knn.append(knn.predict([vetor])[0])

cm_knn = confusion_matrix(y_true, y_pred_knn)

print("\n===== MATRIZ DE CONFUSÃO =====")
print(cm_knn)
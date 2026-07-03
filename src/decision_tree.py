from sklearn.tree import DecisionTreeClassifier
from PIL import Image
import numpy as np
import os
from sklearn.metrics import confusion_matrix

x_treino,y_treino = [],[]
x_teste,y_teste = [],[]

caminho = "data/Bases_Img_Termica_Motor/"

for classe in ["H_F","H_M"]:
  pasta = os.path.join(caminho, "Treino_" + classe)
  for arquivo in os.listdir(pasta):
    caminho_arquivo = os.path.join(pasta, arquivo)
    img = Image.open(caminho_arquivo)
    img_array = np.array(img)
    vetor = img_array.flatten()
    x_treino.append(vetor)
    y_treino.append(classe)

  pasta = os.path.join(caminho, "Teste_" + classe)
  for arquivo in os.listdir(pasta):
    caminho_arquivo = os.path.join(pasta, arquivo)
    img = Image.open(caminho_arquivo)
    img_array = np.array(img)
    vetor = img_array.flatten()
    x_teste.append(vetor)
    y_teste.append(classe)

x_treino = np.array(x_treino)
y_treino = np.array(y_treino)
x_teste = np.array(x_teste)
y_teste = np.array(y_teste)

modelo_decision = DecisionTreeClassifier(criterion='gini', splitter='random', max_depth=2, min_samples_split=2, min_samples_leaf=10, random_state=42)
modelo_decision.fit(x_treino, y_treino)

previsao_decision = modelo_decision.predict(x_teste)

matriz_confusao_decision = confusion_matrix(y_teste, previsao_decision)

print("Matriz de confusao Decision Tree:")
print(matriz_confusao_decision)

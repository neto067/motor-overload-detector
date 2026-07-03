import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


# TREINAMENTO
pasta_treino_hf = "data/Bases_Img_Termica_Motor/Treino_H_F"
pasta_treino_hm = "data/Bases_Img_Termica_Motor/Treino_H_M"

X = []
y = []

# Classe 0 = Sobrecarregado
for arquivo in os.listdir(pasta_treino_hf):
    img = Image.open(os.path.join(pasta_treino_hf, arquivo))
    vetor = np.array(img).flatten()
    X.append(vetor)
    y.append(0)

# Classe 1 = Normal
for arquivo in os.listdir(pasta_treino_hm):
    img = Image.open(os.path.join(pasta_treino_hm, arquivo))
    vetor = np.array(img).flatten()
    X.append(vetor)
    y.append(1)

X = np.array(X)
y = np.array(y)


# MODELOS
knn = KNeighborsClassifier(n_neighbors=7)

svm_linear = SVC(
    kernel='linear',
    C=100
)

svm_poly = SVC(
    kernel='poly',
    degree=2,
    coef0=2,
    gamma='auto',
    C=100
)

decision = DecisionTreeClassifier(
    criterion='gini',
    splitter='random',
    max_depth=2,    
    min_samples_split=2,
    min_samples_leaf=10,
    random_state=42
)

random = RandomForestClassifier(
    n_estimators=2,
    criterion='gini',
    max_depth=2,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=42
)

decision.fit(X, y)
random.fit(X, y)
knn.fit(X, y)
svm_linear.fit(X, y)
svm_poly.fit(X, y)


# TESTE
pasta_hf = "Bases_Img_Termica_Motor/Teste_H_F"
pasta_hm = "Bases_Img_Termica_Motor/Teste_H_M"

y_true = []

pred_knn = []
pred_linear = []
pred_poly = []
pred_decision = []
pred_random = []
pred_ensemble = []

# Sobrecarregado 
for arquivo in os.listdir(pasta_hf):

    img = Image.open(os.path.join(pasta_hf, arquivo))
    vetor = np.array(img).flatten()

    y_true.append(0)

    p1 = knn.predict([vetor])[0]
    p2 = svm_linear.predict([vetor])[0]
    p3 = svm_poly.predict([vetor])[0]
    p4 = decision.predict([vetor])[0]
    p5 = random.predict([vetor])[0]

    pred_knn.append(p1)
    pred_linear.append(p2)
    pred_poly.append(p3)
    pred_decision.append(p4)
    pred_random.append(p5)

    votos = [p1, p2, p3, p4, p5]

    if votos.count(0) >= 2:
        pred_ensemble.append(0)
    else:
        pred_ensemble.append(1)

# Normal 
for arquivo in os.listdir(pasta_hm):

    img = Image.open(os.path.join(pasta_hm, arquivo))
    vetor = np.array(img).flatten()

    y_true.append(1)

    p1 = knn.predict([vetor])[0]
    p2 = svm_linear.predict([vetor])[0]
    p3 = svm_poly.predict([vetor])[0]
    p4 = decision.predict([vetor])[0]
    p5 = random.predict([vetor])[0]

    pred_knn.append(p1)
    pred_linear.append(p2)
    pred_poly.append(p3)
    pred_decision.append(p4)
    pred_random.append(p5)

    votos = [p1, p2, p3, p4, p5]


    if votos.count(0) >= 2:
        pred_ensemble.append(0)
    else:
        pred_ensemble.append(1)


# MATRIZES
cm_knn = confusion_matrix(y_true, pred_knn)
cm_linear = confusion_matrix(y_true, pred_linear)
cm_poly = confusion_matrix(y_true, pred_poly)
cm_decision = confusion_matrix(y_true, pred_decision)
cm_random = confusion_matrix(y_true, pred_random)

cm_ensemble = confusion_matrix(y_true, pred_ensemble)

print("\n===== MATRIZ KNN =====")
print(cm_knn)

print("\n===== MATRIZ SVM LINEAR =====")
print(cm_linear)

print("\n===== MATRIZ SVM POLINOMIAL =====")
print(cm_poly)

print("\n===== MATRIZ DECISION TREE =====")
print(cm_decision)

print("\n===== MATRIZ RANDOM FOREST =====")
print(cm_random)

print("\n===== MATRIZ ENSEMBLE =====")
print(cm_ensemble)


# GRÁFICOS
fig, ax = plt.subplots(3, 2, figsize=(14, 16))


plt.subplots_adjust(
    left=0.08,
    right=0.97,
    top=0.95,
    bottom=0.05,
    hspace=0.55,   
    wspace=0.35    
)

# KNN
ConfusionMatrixDisplay(
    cm_knn,
    display_labels=["Sobrecarrgd", "Normal"]
).plot(ax=ax[0,0], colorbar=False)
ax[0,0].set_title("KNN", fontsize=12)

# SVM Linear
ConfusionMatrixDisplay(
    cm_linear,
    display_labels=["Sobrecarrgd", "Normal"]
).plot(ax=ax[0,1], colorbar=False)
ax[0,1].set_title("SVM Linear", fontsize=12)

# SVM Polinomial
ConfusionMatrixDisplay(
    cm_poly,
    display_labels=["Sobrecarrgd", "Normal"]
).plot(ax=ax[1,0], colorbar=False)
ax[1,0].set_title("SVM Polinomial", fontsize=12)

# Decision Tree
ConfusionMatrixDisplay(
    cm_decision,
    display_labels=["Sobrecarrgd", "Normal"]
).plot(ax=ax[1,1], colorbar=False)
ax[1,1].set_title("Decision Tree", fontsize=12)

# Random Forest
ConfusionMatrixDisplay(
    cm_random,
    display_labels=["Sobrecarrgd", "Normal"]
).plot(ax=ax[2,0], colorbar=False)
ax[2,0].set_title("Random Forest", fontsize=12)

# Ensemble
ConfusionMatrixDisplay(
    cm_ensemble,
    display_labels=["Sobrecarrgd", "Normal"]
).plot(ax=ax[2,1], colorbar=False)
ax[2,1].set_title("Ensemble (Voto da Maioria)", fontsize=12)

plt.show()
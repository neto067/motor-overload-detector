# motor-overload-detector

Classificação de sobrecarga em motores industriais a partir de imagens térmicas, usando Visão Computacional e Machine Learning. Projeto desenvolvido no **Projeto Integrador 5**.

## 🏭 O problema

Uma planta industrial 100% automatizada enfrenta uma falha crítica em uma balança da linha de produção. O gerente tem duas opções ruins:

- **Parar a produção** para manutenção → grande prejuízo
- **Continuar operando "às cegas"** → risco de sobrecarga severa no motor (chegando a 127% da capacidade)

A solução proposta foi usar as câmeras térmicas já instaladas na linha para classificar, em tempo real, o estado do motor: **Carga Normal** ou **Sobrecarga**, evitando a parada total da fábrica.

## 🔄 Pipeline

```
Imagem térmica → Matriz de pixels → Vetor (flatten) → Modelo de ML → Carga Normal / Sobrecarga
```

1. **Leitura das imagens** térmicas do motor (escala de cinza / RGB)
2. **Vetorização (flatten)**: cada imagem é transformada em um vetor unidimensional
3. **Treinamento** de diferentes classificadores
4. **Avaliação** por matriz de confusão e comparação entre modelos

## 🤖 Modelos implementados

| Arquivo | Modelo |
|---|---|
| `src/knn.py` | KNN (K-Nearest Neighbors) |
| `src/decision_tree.py` | Árvore de Decisão |
| `src/random_forest.py` | Random Forest |
| `src/svm_kernel_linear.py` | SVM com kernel linear |
| `src/svm_kernel_polinomial_2_grau.py` | SVM com kernel polinomial (grau 2) |
| `src/results.py` | Treina todos os modelos, gera as matrizes de confusão de cada um e um **Ensemble por voto da maioria**, com gráficos comparativos |

## ⚙️ Tecnologias

- Python
- NumPy
- Pillow (PIL)
- scikit-learn
- scikit-image
- Matplotlib

## 📁 Estrutura do repositório

```
motor-overload-detector/
├── data/
│   └── Bases_Img_Termica_Motor/
│       ├── Treino_H_F/     # imagens de treino - sobrecarga
│       ├── Treino_H_M/     # imagens de treino - normal
│       ├── Teste_H_F/      # imagens de teste - sobrecarga
│       └── Teste_H_M/      # imagens de teste - normal
├── src/
│   ├── decision_tree.py
│   ├── knn.py
│   ├── random_forest.py
│   ├── results.py
│   ├── svm_kernel_linear.py
│   └── svm_kernel_polinomial_2_grau.py
├── requirements.txt
├── .gitignore
└── README.md
```

> **Nota:** a pasta `data/` está no `.gitignore` por padrão (imagens tendem a pesar o repositório). Se quiser versionar as imagens junto, é só remover essa linha do `.gitignore`.

## 🚀 Como rodar

```bash
# 1. Criar e ativar o ambiente virtual
python -m venv .venv
source .venv/bin/activate      # Linux/Mac
.venv\Scripts\activate         # Windows

# 2. Instalar as dependências
pip install -r requirements.txt

# 3. Rodar um modelo específico
python src/knn.py

# ou rodar a comparação completa entre todos os modelos + ensemble
python src/results.py
```

Todos os scripts devem ser executados a partir da **raiz do projeto**, já que os caminhos das imagens são relativos a `data/`.

## 📊 Resultados

Cada script imprime sua matriz de confusão no terminal. O `results.py` além disso gera um painel com os gráficos de todas as matrizes de confusão lado a lado, incluindo o resultado do **Ensemble (voto da maioria)** dos 5 modelos.

## 💡 Aprendizados

O projeto reforça que, antes de qualquer modelo "ver" uma imagem, é preciso transformar o visual em números — e que boa parte do resultado final depende de um pré-processamento bem feito, não só da escolha do algoritmo.

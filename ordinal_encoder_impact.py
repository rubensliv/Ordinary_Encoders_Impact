import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# --- Fase 1: Criar um dataset de exemplo com variáveis ordinais e um target. ---
print("\n--- Fase 1: Criando o dataset de exemplo ---")

# Definir categorias ordinais e sua ordem
tamanho_categorias = ['P', 'M', 'G', 'GG']
qualidade_categorias = ['Ruim', 'Regular', 'Boa', 'Ótima']

# Gerar dados sintéticos
np.random.seed(42)
n_samples = 1000

data = {
    'tamanho': np.random.choice(tamanho_categorias, n_samples),
    'qualidade': np.random.choice(qualidade_categorias, n_samples),
    'idade': np.random.randint(18, 60, n_samples),
    'salario': np.random.randint(2000, 8000, n_samples)
}
df = pd.DataFrame(data)

# Criar uma variável target (binária) que é influenciada pelas variáveis ordinais
# Por exemplo, quanto maior o tamanho e a qualidade, maior a chance de target = 1
def generate_target(row):
    tamanho_score = tamanho_categorias.index(row['tamanho'])
    qualidade_score = qualidade_categorias.index(row['qualidade'])
    # Aumenta a probabilidade de 1 com scores maiores
    prob_1 = (tamanho_score + qualidade_score) / (len(tamanho_categorias) - 1 + len(qualidade_categorias) - 1)
    return 1 if np.random.rand() < prob_1 else 0

df['target'] = df.apply(generate_target, axis=1)

print("Primeiras 5 linhas do DataFrame original:")
print(df.head())
print(f"Tamanho do dataset: {df.shape[0]} amostras, {df.shape[1]} colunas")

# Separar features (X) e target (y)
X = df.drop('target', axis=1)
y = df['target']

# Dividir em conjuntos de treino e teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

print(f"\nTamanho do conjunto de treino: {X_train.shape[0]}")
print(f"Tamanho do conjunto de teste: {X_test.shape[0]}")

# --- Fase 2: Preparar os dados: dividir em treino/teste e aplicar OrdinalEncoder. ---
print("\n--- Fase 2: Preparando os dados ---")

# Definir as colunas para cada tipo de encoding
ordinal_features = ['tamanho', 'qualidade']
numerical_features = ['idade', 'salario']

# Criar o pré-processador para o OrdinalEncoder
ordinal_transformer = Pipeline(steps=[
    ('ordinal', OrdinalEncoder(categories=[tamanho_categorias, qualidade_categorias]))
])

# Criar o pré-processador para o OneHotEncoder (para comparação, se houvesse nominais)
# onehot_transformer = Pipeline(steps=[
#     ('onehot', OneHotEncoder(handle_unknown='ignore'))
# ])

# Criar o pré-processador para as colunas numéricas (apenas passar)
numerical_transformer = Pipeline(steps=[
    ('passthrough', 'passthrough')
])

# Criar o ColumnTransformer para aplicar diferentes transformações a diferentes colunas
preprocessor_ordinal = ColumnTransformer(
    transformers=[
        ('ord', ordinal_transformer, ordinal_features),
        ('num', numerical_transformer, numerical_features)
    ])

# --- Fase 3: Treinar e avaliar um modelo sem OrdinalEncoder (usando OneHotEncoder para as categóricas) ---
print("\n--- Fase 3: Modelo sem OrdinalEncoder (usando OneHotEncoder para categóricas) ---")

# Para simular 'sem OrdinalEncoder', vamos usar OneHotEncoder para as features ordinais
# Isso irá tratar as categorias como nominais, perdendo a informação de ordem
preprocessor_onehot = ColumnTransformer(
    transformers=[
        ('ohe', OneHotEncoder(handle_unknown='ignore'), ordinal_features),
        ('num', numerical_transformer, numerical_features)
    ])

# Criar o pipeline do modelo sem OrdinalEncoder
model_no_ordinal = Pipeline(steps=[
    ('preprocessor', preprocessor_onehot),
    ('classifier', LogisticRegression(solver='liblinear', random_state=42))
])

# Treinar o modelo
model_no_ordinal.fit(X_train, y_train)

# Fazer previsões e avaliar
y_pred_no_ordinal = model_no_ordinal.predict(X_test)
accuracy_no_ordinal = accuracy_score(y_test, y_pred_no_ordinal)
print(f"Acurácia do modelo SEM OrdinalEncoder: {accuracy_no_ordinal:.4f}")

# --- Fase 4: Treinar e avaliar um modelo com OrdinalEncoder. ---
print("\n--- Fase 4: Modelo COM OrdinalEncoder ---")

# Criar o pipeline do modelo com OrdinalEncoder
model_with_ordinal = Pipeline(steps=[
    ('preprocessor', preprocessor_ordinal),
    ('classifier', LogisticRegression(solver='liblinear', random_state=42))
])

# Treinar o modelo
model_with_ordinal.fit(X_train, y_train)

# Fazer previsões e avaliar
y_pred_with_ordinal = model_with_ordinal.predict(X_test)
accuracy_with_ordinal = accuracy_score(y_test, y_pred_with_ordinal)
print(f"Acurácia do modelo COM OrdinalEncoder: {accuracy_with_ordinal:.4f}")

# --- Fase 5: Comparar os resultados e explicar o impacto. ---
print("\n--- Fase 5: Comparação e Explicação do Impacto ---")
print(f"Diferença na Acurácia (COM - SEM): {accuracy_with_ordinal - accuracy_no_ordinal:.4f}")

if accuracy_with_ordinal > accuracy_no_ordinal:
    print("\nO modelo que utilizou OrdinalEncoder teve uma acurácia MAIOR.")
    print("Isso ocorre porque o OrdinalEncoder preserva a relação de ordem entre as categorias (P < M < G < GG, Ruim < Regular < Boa < Ótima).")
    print("Modelos como Regressão Logística (e outros modelos lineares ou baseados em árvores) podem se beneficiar dessa informação ordinal, pois ela é tratada como uma feature numérica com significado de 'magnitude'.")
    print("Ao usar OneHotEncoder para dados ordinais, a informação de ordem é perdida, e o modelo precisa 'aprender' essa relação a partir de múltiplas colunas binárias, o que pode ser mais difícil ou menos eficiente.")
else:
    print("\nNeste exemplo, a diferença na acurácia foi pequena ou o modelo sem OrdinalEncoder teve desempenho similar/melhor.")
    print("Isso pode acontecer dependendo da complexidade do dataset, do modelo escolhido ou da força da relação ordinal com o target.")
    print("No entanto, para dados genuinamente ordinais, o OrdinalEncoder é conceitualmente mais apropriado e pode levar a modelos mais interpretáveis e, em muitos casos, mais performáticos, especialmente com modelos que podem explorar essa relação linear.")

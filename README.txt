# Análise do Impacto do OrdinalEncoder

## Descrição
Este projeto demonstra o impacto do uso do OrdinalEncoder versus OneHotEncoder em dados categóricos ordinais para machine learning. O estudo compara a performance de modelos de classificação quando aplicam diferentes estratégias de encoding para variáveis categóricas que possuem uma relação de ordem natural.

## Objetivo
Demonstrar como o OrdinalEncoder pode melhorar a performance de modelos de machine learning quando aplicado a dados categóricos ordinais, preservando a informação de ordem que seria perdida com o OneHotEncoder.

## Dataset
O projeto utiliza um dataset sintético com as seguintes características:
- **tamanho**: Categorias ordinais (P, M, G, GG)
- **qualidade**: Categorias ordinais (Ruim, Regular, Boa, Ótima)
- **idade**: Variável numérica (18-60 anos)
- **salario**: Variável numérica (2000-8000)
- **target**: Variável binária influenciada pelas variáveis ordinais

## Metodologia
1. **Criação do Dataset**: Geração de dados sintéticos com 1000 amostras
2. **Divisão dos Dados**: Separação em conjuntos de treino (70%) e teste (30%)
3. **Comparação de Encoders**:
   - Modelo 1: OneHotEncoder para variáveis ordinais (perde informação de ordem)
   - Modelo 2: OrdinalEncoder para variáveis ordinais (preserva informação de ordem)
4. **Avaliação**: Comparação da acurácia dos dois modelos

## Resultados Esperados
O modelo que utiliza OrdinalEncoder deve apresentar melhor performance, pois:
- Preserva a relação de ordem natural entre as categorias
- Permite que algoritmos lineares e baseados em árvores explorem essa informação ordinal
- Reduz a dimensionalidade comparado ao OneHotEncoder
- Facilita a interpretação dos resultados

## Como Executar
1. Instale as dependências: `pip install -r requirements.txt`
2. Execute o script: `python ordinal_encoder_impact.py`

## Dependências
- pandas
- numpy
- scikit-learn

## Autor
Projeto criado para demonstrar o impacto do OrdinalEncoder em machine learning.

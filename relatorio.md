# Relatório Técnico — Predição de Vendas (Big Mart)

**Desafio:** DATA 1 - Code Challenge  
**Autor:** Awo Carvalho
**Data:** Junho de 2026

---

## 1. Contextualização do Problema

A Big Mart, grande rede varejista em expansão, coletou dados de vendas de múltiplos produtos distribuídos em 10 filiais distintas. A diretoria da empresa necessita identificar quais propriedades dos produtos e quais características das filiais exercem maior influência sobre o volume de vendas.

O conjunto de dados disponibilizado contém informações como tipo e visibilidade do produto, MRP (preço máximo de varejo), tipo e tamanho da loja, localização e ano de estabelecimento da filial, entre outras variáveis. O alvo de predição é a coluna `OutletSales`, que representa a receita gerada por produto em cada loja.

---

## 2. Interpretação do Desafio

O problema é caracterizado como uma **tarefa de regressão supervisionada**: dado um conjunto de atributos de produto e filial, estimar numericamente o volume de vendas esperado.

Alguns aspectos tornam o desafio não trivial:

- **Dados faltantes** nas colunas `Weight` (peso do produto) e `OutletSize` (tamanho da filial), exigindo estratégias de imputação adequadas.
- **Variáveis categóricas** sem relação ordinal óbvia (`ProductType`, `OutletType`, `LocationType`), que precisam ser codificadas antes da modelagem.
- **Relações não-lineares** entre as variáveis preditoras e o alvo, tornando modelos lineares simples insuficientes para capturar os padrões presentes nos dados.

---

## 3. Arquitetura e Abordagem Escolhida

A solução foi estruturada em três etapas sequenciais:

### 3.1 Análise Exploratória e Preparação dos Dados

- **Encoding ordinal** das variáveis categóricas relevantes, atribuindo ordem numérica com base em critério de negócio (ex.: `Grocery Store` < `Supermarket Type1` < ... < `Supermarket Type3`; categorias de produto ordenadas por peso esperado crescente).
- **Análise de correlação linear** via matriz de correlação numérica, seguida de visualização em gráfico de barras para identificar as variáveis mais associadas a `OutletSales`.
- **Análise não-linear** com `DecisionTreeRegressor` (profundidade máxima 3), utilizada como ferramenta exploratória para revelar interações entre variáveis que a correlação de Pearson não captura.

### 3.2 Modelo Preditivo

Foi adotado o **XGBoost (`XGBRegressor`)** como modelo final, com os seguintes hiperparâmetros:

| Parâmetro | Valor |
|---|---|
| `n_estimators` | 100 |
| `learning_rate` | 0.1 |
| `max_depth` | 3 |
| `random_state` | 42 |

A divisão treino/teste foi feita com `train_test_split` (80%/20%, `random_state=42`) e a métrica de avaliação utilizada foi o **coeficiente de determinação R²**.

### 3.3 Predição e Exportação

O conjunto de teste (`Test-Set.csv`) foi submetido às mesmas transformações aplicadas ao treino e as predições finais foram exportadas em `Predictions.csv`.

---

## 4. Principais Decisões Técnicas

**Imputação de `Weight` pela média global**  
A análise de correlação não revelou nenhuma variável com correlação linear suficientemente forte com `Weight` para justificar imputação por modelo. A média simples foi adotada como estratégia conservadora e sem risco de vazamento de informação.

**Imputação de `OutletSize` pela moda por `LocationType`**  
A correlação moderada observada entre `outlet_size_order` e `location_type_order` indicou que o tipo de localização é um proxy razoável para o tamanho da filial. Usar a moda por grupo preserva a distribuição categórica original melhor do que uma imputação global.

**Encoding ordinal manual (em vez de one-hot)**  
Variáveis como `OutletType` possuem uma progressão de porte e capacidade que justifica uma codificação ordinal. O encoding manual também reduz a dimensionalidade, evitando o espalhamento de features que poderia diluir o sinal para o XGBoost em conjuntos de dados de tamanho moderado.

**Escolha do XGBoost**  
A árvore de decisão exploratória confirmou a presença de interações não-lineares entre `MRP`, `OutletType`, `EstablishmentYear` e `ProductVisibility`. O XGBoost, como ensemble de árvores com gradient boosting, é particularmente adequado para capturar essas interações sem necessidade de feature engineering manual extenso.

**Features utilizadas**  
Apenas as colunas numéricas (após encoding) foram passadas ao modelo, via `_get_numeric_data()`. Colunas de identificação (`ProductID`, `OutletID`) e a string categórica original foram excluídas implicitamente.

---

## 5. Dificuldades Encontradas

**Ausência de correlação linear com `Weight`**  
A falta de um preditor claro para `Weight` impossibilitou uma imputação mais sofisticada (ex.: KNN ou regressão). A solução pela média, apesar de simples, pode introduzir ruído para produtos cujo peso é significativamente distinto da média da categoria.

**Risco de vazamento no pré-processamento do teste**  
A imputação de `Weight` no conjunto de teste foi calculada com base na média do próprio conjunto de teste (`df_test['Weight'].dropna()`), em vez de reutilizar a média calculada no treino. Isso é formalmente um vazamento leve, pois em produção a média do treino deveria ser persistida e aplicada.

**Ausência de validação cruzada**  
A avaliação foi realizada com uma única divisão treino/teste, o que torna a estimativa de R² sensível ao `random_state` escolhido e pode não refletir a capacidade de generalização real do modelo.

**Encoding ordinal com pressupostos de negócio não validados**  
A ordenação manual de categorias como `ProductType` por peso esperado é uma heurística razoável, mas não foi validada empiricamente contra os dados reais de peso. Erros nessa ordenação podem introduzir viés na feature `product_type_order`.

---

## 6. Possíveis Melhorias Futuras

- **Pipeline de pré-processamento com `sklearn.Pipeline`**: encapsular transformações e o modelo em um pipeline único, garantindo que parâmetros de imputação (média de `Weight`, moda de `OutletSize`) sejam aprendidos apenas no treino e aplicados corretamente ao teste.
- **Validação cruzada (K-Fold)**: substituir a divisão única por `KFold` ou `cross_val_score` para obter uma estimativa mais robusta do R².
- **Otimização de hiperparâmetros**: utilizar `GridSearchCV` ou `Optuna` para explorar o espaço de `n_estimators`, `learning_rate`, `max_depth`, `subsample` e `colsample_bytree` do XGBoost.
- **Feature engineering**: criar features derivadas, como `anos_desde_estabelecimento` (2026 − `EstablishmentYear`) para linearizar a relação temporal, ou razões entre `MRP` e tipo de loja.
- **Análise de importância de features (SHAP)**: substituir a árvore exploratória por valores SHAP para explicabilidade mais precisa e consistente do modelo final.
- **Tratamento de outliers em `OutletSales`**: investigar e tratar possíveis valores extremos que podem inflar ou distorcer o treinamento.
- **Encoding alternativo para `ProductType`**: testar target encoding ou embeddings categóricos, que capturam melhor a relação entre a categoria e a variável alvo do que uma ordem heurística.

---

## 7. Conclusão

O modelo desenvolvido aplica uma abordagem sólida ao problema de predição de vendas da Big Mart: a fase exploratória é conduzida com rigor — combinando análise de correlação linear e árvore de decisão para justificar as escolhas de modelagem — e o XGBoost é uma escolha tecnicamente adequada dado o perfil não-linear dos dados.

As decisões de imputação e encoding, embora funcionais, apresentam pontos de melhoria relevantes — especialmente a persistência dos parâmetros do treino para aplicação no teste e a validação da ordenação ordinal das categorias. A ausência de validação cruzada é a principal limitação para confiar na estimativa de desempenho reportada.

No conjunto, a solução demonstra domínio do fluxo completo de um projeto de ciência de dados — da exploração à predição —, com espaço para evolução em robustez, reprodutibilidade e explicabilidade.

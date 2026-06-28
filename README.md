# DATA 1 - Code Challenge: Outlet Sales Prediction

Análise exploratória e modelo preditivo de vendas (`OutletSales`) para produtos de varejo usando **XGBoost**, desenvolvido em Python/Jupyter Notebook.

---

## Estrutura do projeto

```
.
├── data/
│   ├── Train-Set.csv       # Dados de treino
│   ├── Test-Set.csv        # Dados de teste (sem OutletSales)
│   └── Predictions.csv     # Saída gerada pelo notebook
└── model.ipynb             # Notebook principal
```

---

## Fluxo do notebook

| Seção | Descrição |
|---|---|
| **1 – Data Modeling & Analysis** | Encoding de variáveis categóricas, preenchimento de nulos (média para `Weight`, moda por `LocationType` para `OutletSize`), correlação linear e análise via Decision Tree |
| **2 – Model Training** | Treinamento de `XGBRegressor` (100 estimadores, `learning_rate=0.1`, `max_depth=3`), avaliado com R² em treino e teste |
| **3 – Data Prediction** | Pré-processamento do conjunto de teste com as mesmas transformações, geração de predições e exportação para `Predictions.csv` |

---

## Configuração do ambiente

### Pré-requisitos

- Python **3.8+**
- pip

### Instalação

```bash
pip install -r requirements.txt
```

Ou instalação direta:

```bash
pip install pandas numpy matplotlib scikit-learn xgboost jupyter
```

### Execução

```bash
jupyter notebook model.ipynb
```

> **Atenção:** os caminhos dos arquivos CSV estão configurados como `..\\data\\Train-Set.csv` (Windows). Em Linux/macOS, ajuste para `../data/Train-Set.csv` nas células de leitura (`pd.read_csv`) e exportação (`df_test.to_csv`).

---

## Principais dependências

| Biblioteca | Uso |
|---|---|
| `pandas` | Leitura, limpeza e manipulação de dados |
| `numpy` | Cálculo de média para imputação de `Weight` |
| `matplotlib` | Visualização de correlações |
| `scikit-learn` | `DecisionTreeRegressor`, `train_test_split`, `r2_score` |
| `xgboost` | Modelo principal de regressão (`XGBRegressor`) |

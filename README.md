# Predicción de Resultados — FIFA World Cup 2026

Proyecto final del curso de Data Science & Machine Learning. Predice los resultados de los partidos del Mundial 2026 usando datos históricos de todos los Mundiales FIFA y un modelo XGBoost con explicaciones SHAP.

## Problema

**Tarea:** Clasificación multi-clase  
**Variable objetivo:** Resultado del partido desde la perspectiva del equipo local:
- `H` → Home Win (victoria local)
- `D` → Draw (empate)
- `A` → Away Win (victoria visitante)

**Métrica principal:** F1-Score Macro

## Estructura del repositorio

```
.
├── worldcup_2026_prediction.ipynb   # Notebook principal
├── data/
│   ├── clean_fifa_worldcup_historical_data.csv   # Historial de partidos (1930–2022)
│   ├── format_fixture_data.csv                   # Fixture del Mundial 2026
│   ├── grupos_2026.json                          # Grupos y equipos clasificados 2026
│   └── predicciones_2026.csv                     # Predicciones generadas (output)
├── plots/                           # Visualizaciones generadas automáticamente
└── README.md
```

## Dataset

Fuente: [Kaggle — FIFA World Cup 2026 Dataset](https://www.kaggle.com/)

| Archivo | Descripción | Filas |
|---|---|---|
| `clean_fifa_worldcup_historical_data.csv` | Partidos históricos 1930–2022 con goles | 965 |
| `format_fixture_data.csv` | Fixture completo del Mundial 2026 | 104 |
| `grupos_2026.json` | 12 grupos con 4 equipos cada uno (48 selecciones) | — |

## Cómo reproducir

### 1. Clonar el repositorio

```bash
git clone <URL_DEL_REPO>
cd worldcup-2026-prediction
```

### 2. Instalar dependencias

```bash
pip install -r requirements.txt
```

O manualmente:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost shap jupyter
```

### 3. Ejecutar el notebook

```bash
jupyter notebook worldcup_2026_prediction.ipynb
```

Ejecutar todas las celdas en orden (`Kernel → Restart & Run All`).

## Pipeline de Machine Learning

```
Datos históricos
      ↓
   EDA
      ↓
Feature Engineering
  · Stats por equipo (win rate, goles, experiencia)
  · Features diferenciales local-visitante
  · Estadísticas head-to-head
      ↓
Entrenamiento + GridSearchCV (5-Fold CV)
  · Logistic Regression
  · Random Forest
  · XGBoost  ← modelo seleccionado
      ↓
Evaluación (F1 Macro, Accuracy, Log-Loss)
      ↓
Análisis SHAP
      ↓
Predicciones World Cup 2026
```

## Resultados principales

| Modelo | F1 Macro | Accuracy | Log-Loss |
|---|---|---|---|
| Logistic Regression | 0.701 | 0.762 | — |
| Random Forest | 0.744 | 0.798 | — |
| **XGBoost** | **0.748** | **0.793** | **0.483** |

Evaluado en un hold-out set del 20% (193 partidos). Split estratificado, 5-Fold CV durante optimización.

## Features más importantes (SHAP)

1. `diff_win_rate` — Diferencia en tasa de victoria local vs visitante
2. `diff_goal_diff_avg` — Diferencia en promedio de diferencia de goles
3. `home_win_rate` / `away_win_rate` — Rendimiento histórico de cada equipo
4. `h2h_goal_diff` — Historial directo entre ambas selecciones
5. `home_goals_for_avg` — Poder ofensivo del equipo local

## Requisitos

- Python 3.8+
- pandas, numpy
- matplotlib, seaborn
- scikit-learn
- xgboost
- shap
- jupyter

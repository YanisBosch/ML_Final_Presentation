# Communities and Crime: Machine Learning for Violent Crime Prediction

## Project Overview

This project investigates the application of machine learning and statistical analysis to predict violent crime rates across communities in the United States.

Using socioeconomic, demographic, and law enforcement data, the project aims to identify factors associated with violent crime and investigate conditions under which predicted crime rates are minimized.

The problem is formulated as a supervised machine learning regression task.

## Project Objectives

- Predict the number of violent crimes per 100,000 inhabitants.
- Explore relationships between socioeconomic indicators and violent crime rates.
- Identify relevant predictive features.
- Investigate the impact of demographic, economic, and law enforcement variables.
- Evaluate the predictive performance of machine learning models.
- Investigate optimal conditions associated with lower predicted violent crime rates.

## Dataset

The project uses the **Communities and Crime dataset** from the UCI Machine Learning Repository.

The dataset combines information from three major sources:

- 1990 United States Census.
- 1990 Law Enforcement Management and Administrative Statistics (LEMAS) survey.
- 1995 FBI Uniform Crime Reports (UCR).

### Dataset Characteristics

| Characteristic | Description |
|---|---|
| Dataset | Communities and Crime |
| Number of instances | 1,994 |
| Number of attributes | 128 |
| Data type | Multivariate |
| Attribute type | Real-valued |
| Machine learning task | Regression |
| Missing values | Yes |
| Normalization | [0, 1] |
| Target variable | ViolentCrimesPerPop |
| Dataset creator | Michael Redmond |
| Publication year | 2009 |

Dataset source: [UCI Machine Learning Repository – Communities and Crime](https://archive.ics.uci.edu/dataset/183/communities+and+crime)

## Methodology

### 1. Data Preprocessing

- Data cleaning and preparation.
- Missing value analysis and treatment.
- Identification of relevant numerical features.
- Removal of non-predictive identifiers.
- Preparation of data for regression modelling.

### 2. Exploratory Data Analysis

- Descriptive statistical analysis.
- Feature distribution analysis.
- Correlation analysis.
- Investigation of socioeconomic and demographic indicators.
- Analysis of relationships between explanatory variables and violent crime rates.

### 3. Feature Selection

- Identification of relevant predictive variables.
- Investigation of redundant and correlated features.
- Analysis of feature relevance and importance.
- Dimensionality reduction where appropriate.

### 4. Machine Learning and Predictive Modelling

The predictive modelling component focuses on estimating violent crime rates using supervised regression techniques.

The objectives include:

- Model training and validation.
- Model performance comparison.
- Hyperparameter selection.
- Assessment of predictive accuracy and generalization.

### 5. Optimization and Scenario Analysis

This component investigates combinations of explanatory variables associated with lower predicted violent crime rates.

The objective is to explore how variations in socioeconomic and community-level indicators influence model predictions while accounting for realistic constraints.

### 6. Model Evaluation

The regression models can be assessed using standard performance metrics, including:

- Mean Absolute Error (MAE).
- Mean Squared Error (MSE).
- Root Mean Squared Error (RMSE).
- Coefficient of Determination (R²).

## Target Variable

The target variable, **ViolentCrimesPerPop**, represents the normalized number of violent crimes per 100,000 inhabitants.

Violent crimes include:

- Murder.
- Rape.
- Robbery.
- Assault.

The prediction is performed on the normalized target scale provided by the dataset.

## Technical and Research Areas

- Machine Learning
- Supervised Learning
- Regression Analysis
- Exploratory Data Analysis
- Statistical Modelling
- Feature Selection
- Predictive Analytics
- Mathematical Optimization
- Socioeconomic Data Analysis

## Limitations and Ethical Considerations

The dataset contains historical observations and missing values, particularly for law enforcement variables.

Predictive relationships should not be interpreted as causal relationships. Demographic and socioeconomic variables may also reflect historical inequalities, reporting biases, and structural disparities.

The optimization results represent model-based scenarios rather than proven crime reduction interventions.

This project is intended for academic and research purposes and should not be used for individual risk profiling or automated policing decisions.

## Academic Context

This project was developed as part of the Master in Data Science programme at the University of Luxembourg.

It demonstrates the application of machine learning, statistical analysis, and optimization techniques to a real-world socioeconomic prediction problem.

## Acknowledgements

The Communities and Crime dataset was created by Michael Redmond and is available through the UCI Machine Learning Repository.

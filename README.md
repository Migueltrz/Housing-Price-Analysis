# Housing Price Regression Analysis

![Python](https://img.shields.io/badge/python-3.8%2B-blue?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/pandas-data%20analysis-purple?logo=pandas)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-machine%20learning-orange?logo=scikit-learn)
![License](https://img.shields.io/badge/license-MIT-yellow)
![Status](https://img.shields.io/badge/status-active-success)

---

# Table of Contents

1. [Overview](#overview)
2. [Project Objectives](#project-objectives)
3. [Technologies Used](#technologies-used)
4. [Importing Libraries](#1-importing-libraries)
5. [Dataset Exploration](#2-dataset-exploration)
6. [Correlation Matrix](#3-correlation-matrix)
7. [Geographic Visualization](#4-geographic-visualization-of-housing-prices)
8. [Distribution Analysis](#5-distribution-of-important-variables)
9. [Feature Relationships](#6-relationship-between-variables)
10. [Outlier Detection](#7-outlier-detection-and-cleaning)
11. [Train/Test Split](#8-traintest-split)
12. [Linear Regression Model](#9-linear-regression-model)
13. [Polynomial Regression](#10-polynomial-regression)
14. [Multiple Linear Regression](#11-multiple-linear-regression)
15. [Extended Feature Model](#12-extended-feature-model)
16. [Multivariable Polynomial Regression](#13-multivariable-polynomial-regression)
17. [Results](#results)
18. [How to Run the Project](#how-to-run-the-project)
19. [License](#license)

---

# Overview

This project performs an **exploratory data analysis (EDA)** and implements **machine learning regression models** to analyze and predict housing prices.

The dataset contains information about housing properties including:

- Living area
- Property grade
- Geographic coordinates
- Bedrooms and bathrooms
- View and waterfront features

Using these variables, the project explores how different housing characteristics influence property prices and builds regression models to estimate house values.

---

# Project Objectives

The main goals of this project are:

- Perform exploratory data analysis
- Visualize relationships between housing variables
- Identify the most important predictors of housing price
- Train regression models to estimate property value
- Compare simple and complex regression approaches

---

# Technologies Used

This project uses the following technologies:

- **Python**
- **Pandas**
- **NumPy**
- **Matplotlib**
- **Seaborn**
- **Scikit-Learn**
- **Jupyter Notebook**

---

# 1. Importing Libraries

The notebook begins by importing the necessary libraries for data manipulation, visualization, and machine learning.

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score, mean_squared_error
```

These libraries allow us to:

- manipulate structured data
- perform numerical calculations
- visualize data patterns
- train regression models

---

# 2. Dataset Exploration

After loading the dataset, the first step is to inspect its statistical properties.

```python
df.describe()
```

This generates summary statistics including:

- mean
- standard deviation
- minimum and maximum values
- quartiles

This step helps identify **data ranges and potential anomalies**.

---

# 3. Correlation Matrix

A correlation matrix is computed to analyze relationships between variables.

```python
correlation_matrix = df.corr()

plt.figure(figsize=(8, 6))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix')
plt.show()
```

The heatmap highlights which variables are strongly correlated with housing price.

Common strong predictors include:

- living area
- grade
- location

---

# 4. Geographic Visualization of Housing Prices

The dataset includes latitude and longitude coordinates that allow spatial visualization.

```python
X = df['long']
Y = df['lat']
colors = df['price']

norm = Normalize(vmin=0, vmax=800000)
mapper = ScalarMappable(norm=norm, cmap='coolwarm')
rgba_colors = mapper.to_rgba(colors)

plt.scatter(X, Y, c=rgba_colors)
```

This map shows how housing prices vary geographically.

Higher price clusters typically appear in specific areas.

---

# 5. Distribution of Important Variables

Histograms are used to understand the distribution of important variables.

```python
sns.histplot(df['sqft_living'], kde=True)
sns.histplot(df['grade'], kde=True)
sns.histplot(df['price'], kde=True)
```

These plots reveal:

- skewed distributions
- concentration of values
- potential outliers

---

# 6. Relationship Between Variables

Scatter plots help analyze relationships between housing features and price.

```python
sns.scatterplot(x='sqft_living', y='price', hue='condition', data=df)
```

Another plot analyzes the effect of property grade.

```python
sns.scatterplot(x='sqft_living', y='price', hue='grade', data=df)
```

These visualizations show that **larger houses with higher grade tend to have higher prices**.

---

# 7. Outlier Detection and Cleaning

Outliers are detected using the **Interquartile Range (IQR) method**.

```python
Q1 = df['sqft_living'].quantile(0.25)
Q3 = df['sqft_living'].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

cleaned_df = df[(df['sqft_living'] >= lower_limit) & (df['sqft_living'] <= upper_limit)]
```

Removing extreme values improves model stability.

---

# 8. Train/Test Split

The dataset is divided into training and testing sets.

```python
X = df[['sqft_living', 'grade']]
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

This ensures the model is evaluated on **unseen data**.

---

# 9. Linear Regression Model

A simple regression model is trained using house size.

```python
lm = LinearRegression()
lm.fit(X_train[['sqft_living']], y_train)

y_pred_lm = lm.predict(X_test[['sqft_living']])
```

The coefficient of determination is computed:

```python
r2_score(y_test, y_pred_lm)
```

---

# 10. Polynomial Regression

Polynomial regression is used to capture nonlinear relationships.

```python
poly = PolynomialFeatures(degree=2)

X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

lm_poly = LinearRegression()
lm_poly.fit(X_train_poly, y_train)
```

Polynomial features allow the model to learn **curved relationships** between variables.

---

# 11. Multiple Linear Regression

The model is expanded to include multiple predictors.

```python
lm_multiple = LinearRegression()
lm_multiple.fit(X_train, y_train)

y_pred_lm_multiple = lm_multiple.predict(X_test)
```

Using multiple features improves prediction accuracy.

---

# 12. Extended Feature Model

Additional variables are incorporated into the regression model.

```python
X = df[['sqft_living','grade','lat','waterfront','view','bathrooms','bedrooms']]
y = df['price']
```

This allows the model to capture more complex housing characteristics.

---

# 13. Multivariable Polynomial Regression

A polynomial transformation is applied to multiple variables.

```python
poly = PolynomialFeatures(degree=2)
```

This enables the model to capture **interactions between housing features**.

---

# 14. Results 

The exploratory analysis and regression models reveal several important patterns in the housing dataset.

## Key Predictive Variables

The correlation analysis and scatter plots indicate that some variables have a stronger influence on housing price:

### Living Area (`sqft_living`)

One of the strongest predictors of price is the **living area of the property**.

Scatter plots show a clear positive trend:

- larger houses generally have higher prices
- price growth is not perfectly linear
- large houses exhibit greater price variability

This suggests that while size strongly influences price, other factors also play a role.

---

### Property Grade

The **grade variable**, which represents construction quality and design level, also shows a strong relationship with price.

Higher grade houses tend to have:

- better construction materials
- improved architectural design
- higher market value

Scatter plots indicate that houses with higher grade categories consistently appear in higher price ranges.

---

### Geographic Location

The geographic visualization of prices using **latitude and longitude** reveals spatial clustering.

Observations include:

- expensive properties tend to concentrate in specific geographic areas
- location strongly influences housing price
- certain regions display higher average property values

This confirms that **real estate value is strongly location-dependent**.

---

## Distribution of Housing Prices

The histogram of housing prices shows a **right-skewed distribution**.

Key observations:

- most houses fall within a moderate price range
- a small number of houses have extremely high prices
- these high-value properties act as outliers

Such distributions are common in real estate markets where luxury properties form a small but high-value segment.

---

## Effect of Outliers

Outliers were identified using the **Interquartile Range (IQR) method**.

Removing extreme values helps:

- stabilize regression models
- reduce prediction bias
- improve interpretability of relationships between variables

Outlier removal is particularly important in regression models because extreme values can disproportionately influence the model coefficients.

---

## Model Behavior

Several regression models were implemented to understand the relationship between housing features and price.

### Linear Regression

The simple linear regression model uses **living area as the primary predictor**.

This model demonstrates that:

- house size alone explains a large portion of price variation
- the relationship between size and price is generally positive

However, price variation still exists for houses of similar sizes due to additional factors.

---

### Polynomial Regression

Polynomial regression introduces nonlinear relationships between variables.

This allows the model to capture:

- curved relationships between size and price
- more complex interactions between housing characteristics

Polynomial models often provide improved flexibility but may introduce overfitting if the model becomes too complex.

---

### Multiple Linear Regression

Including multiple predictors significantly improves the model's explanatory power.

Features used include:

- living area
- grade
- geographic location
- number of bedrooms and bathrooms
- waterfront presence
- view quality

Combining these variables allows the model to better approximate the real housing market dynamics.

---

## Overall Insights

From the analysis we can conclude:

- **House size is one of the strongest predictors of price**
- **Location plays a crucial role in determining property value**
- **Construction quality strongly affects market price**
- **Multiple features are required to model housing prices accurately**

Simple models capture general trends, while multivariable models provide a more realistic representation of housing price behavior.

---

## Limitations

Although the regression models capture important relationships, several limitations remain:

- housing prices depend on many external factors not included in the dataset
- economic conditions and market trends are not modeled
- nonlinear interactions between variables may require more advanced models

Future improvements could include:

- Random Forest regression
- Gradient boosting models
- Neural network approaches
---

# How to Run the Project

Clone the repository:

```bash
git clone https://github.com/your-username/housing-price-regression.git
```

Install dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

Run the notebook:

```bash
jupyter notebook
```

Open:

```
Housing-Price-Regression-Analysis.ipynb
```

---



# License

This project is distributed under the **MIT License**.  
Refer to the `LICENSE` file for detailed terms.

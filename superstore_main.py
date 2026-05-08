import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("Sample - Superstore.csv", encoding='latin1')

def clear():
    os.system('cls' if os.name == 'nt' else 'clear')

def pause():
    input("\nPress Enter to continue...")

def title(t):
    print("\n" + "="*50)
    print(t)
    print("="*50)

# -------------------------------
# 1. DATASET OVERVIEW
# -------------------------------
def dataset_overview():
    title("DATASET OVERVIEW")
    print(df.head())
    print("\nShape:", df.shape)
    print("\nColumns:", df.columns)
    print("\nSummary Stats:\n", df.describe())

# -------------------------------
# 2. STATISTICAL ANALYSIS
# -------------------------------
def statistics():
    title("STATISTICAL ANALYSIS")

    num = df.select_dtypes(include=np.number)
    print("\nMean:\n", num.mean())
    print("\nMedian:\n", num.median())
    print("\nMode:\n", num.mode().iloc[0])
    print("\nVariance:\n", num.var())
    print("\nStd Dev:\n", num.std())

# -------------------------------
# 3. UNIVARIATE ANALYSIS
# -------------------------------
def univariate():
    title("UNIVARIATE ANALYSIS")

    plt.figure()
    df['Sales'].hist()
    plt.title("Sales Distribution")

    plt.text(0.5, 0.02,
    "Histogram: Distribution of Sales\nTall bars = frequent values",
    transform=plt.gca().transAxes, ha='center',
    bbox=dict(facecolor='yellow', alpha=0.5))

    plt.show()

    plt.figure()
    sns.boxplot(x=df['Profit'])
    plt.title("Profit Boxplot")

    plt.annotate("Outliers",
                 xy=(0.7, 0.5), xycoords='axes fraction',
                 xytext=(0.9, 0.8),
                 arrowprops=dict(facecolor='red'),
                 bbox=dict(facecolor='lightblue', alpha=0.6))

    plt.show()

# -------------------------------
# 4. BIVARIATE ANALYSIS
# -------------------------------
def bivariate():
    title("BIVARIATE ANALYSIS")

    plt.figure()
    plt.scatter(df['Sales'], df['Profit'])
    plt.xlabel("Sales")
    plt.ylabel("Profit")
    plt.title("Sales vs Profit")

    plt.text(0.5, 0.02,
    "Shows relationship between Sales & Profit",
    transform=plt.gca().transAxes, ha='center',
    bbox=dict(facecolor='lightgreen', alpha=0.5))

    plt.show()

    plt.figure()
    sns.barplot(x='Category', y='Sales', data=df)
    plt.title("Category vs Sales")
    plt.xticks(rotation=30)

    plt.annotate("Highest Sales Category",
                 xy=(1, df.groupby('Category')['Sales'].mean().max()),
                 xytext=(1.5, df['Sales'].max()),
                 arrowprops=dict(facecolor='black'),
                 bbox=dict(facecolor='orange', alpha=0.6))

    plt.show()

# -------------------------------
# 5. MULTIVARIATE ANALYSIS
# -------------------------------
def multivariate():
    title("MULTIVARIATE ANALYSIS")

    sns.pairplot(df[['Sales','Profit','Quantity','Discount']])
    plt.show()

    plt.figure()
    sns.heatmap(df[['Sales','Profit','Quantity','Discount']].corr(), annot=True)
    plt.title("Correlation Heatmap")

    plt.text(0.5, -0.15,
    "Correlation: +1 strong positive, -1 negative",
    transform=plt.gca().transAxes, ha='center',
    bbox=dict(facecolor='pink', alpha=0.5))

    plt.show()

# -------------------------------
# 6. CATEGORY ANALYSIS
# -------------------------------
def category_analysis():
    title("CATEGORY ANALYSIS")

    plt.figure()
    sns.countplot(x='Category', data=df)
    plt.title("Count by Category")

    plt.text(0.5, 0.02,
    "Shows count of records per category",
    transform=plt.gca().transAxes, ha='center',
    bbox=dict(facecolor='cyan', alpha=0.5))

    plt.show()

    plt.figure()
    sns.boxplot(x='Category', y='Profit', data=df)
    plt.title("Category vs Profit")

    plt.annotate("Profit Spread",
                 xy=(1, 0),
                 xytext=(2, 2000),
                 arrowprops=dict(facecolor='blue'),
                 bbox=dict(facecolor='yellow', alpha=0.6))

    plt.show()

# -------------------------------
# 7. REGION ANALYSIS
# -------------------------------
def region_analysis():
    title("REGION ANALYSIS")

    plt.figure()
    sns.barplot(x='Region', y='Sales', data=df)
    plt.title("Region vs Sales")

    plt.text(0.5, 0.02,
    "Comparison of sales by region",
    transform=plt.gca().transAxes, ha='center',
    bbox=dict(facecolor='lightblue', alpha=0.5))

    plt.show()

# -------------------------------
# 8. MISSING VALUES
# -------------------------------
def missing():
    title("MISSING VALUES")
    print(df.isnull().sum())

# -------------------------------
# 9. OUTLIERS
# -------------------------------
def outliers():
    title("OUTLIERS")

    plt.figure()
    sns.boxplot(df['Sales'])
    plt.title("Sales Outliers")

    plt.annotate("Extreme Values",
                 xy=(0.6, 0.5),
                 xytext=(0.8, 0.8),
                 arrowprops=dict(facecolor='red'),
                 bbox=dict(facecolor='pink', alpha=0.6))

    plt.show()

# -------------------------------
# 10. CORRELATION ANALYSIS
# -------------------------------
def correlation():
    title("CORRELATION ANALYSIS")

    corr = df.corr(numeric_only=True)
    print(corr)

    plt.figure()
    sns.heatmap(corr, annot=True)

    plt.text(0.5, -0.15,
    "Shows relationship between numeric variables",
    transform=plt.gca().transAxes, ha='center',
    bbox=dict(facecolor='lightgreen', alpha=0.5))

    plt.show()

# -------------------------------
# 11. REGRESSION MODEL
# -------------------------------
def regression():
    title("REGRESSION MODEL")

    X = df[['Quantity', 'Discount']]
    y = df['Sales']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("\nModel Coefficients:", model.coef_)

    plt.figure()
    plt.scatter(y_test, y_pred)
    plt.title("Actual vs Predicted")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")

    plt.text(0.5, 0.02,
    "Closer points = better prediction",
    transform=plt.gca().transAxes, ha='center',
    bbox=dict(facecolor='yellow', alpha=0.5))

    plt.show()

    return y_test, y_pred

# -------------------------------
# 12. MODEL EVALUATION
# -------------------------------
def evaluation():
    title("MODEL EVALUATION")

    y_test, y_pred = regression()

    print("\nMAE:", mean_absolute_error(y_test, y_pred))
    print("MSE:", mean_squared_error(y_test, y_pred))
    print("R2 Score:", r2_score(y_test, y_pred))

# -------------------------------
# MENU
# -------------------------------
def menu():
    while True:
        clear()
        print("\n===== SUPERSTORE ANALYSIS SYSTEM =====")
        print("1. Dataset Overview")
        print("2. Statistical Analysis")
        print("3. Univariate Analysis")
        print("4. Bivariate Analysis")
        print("5. Multivariate Analysis")
        print("6. Category Analysis")
        print("7. Region Analysis")
        print("8. Missing Values")
        print("9. Outliers")
        print("10. Correlation")
        print("11. Regression Model")
        print("12. Model Evaluation")
        print("13. Exit")

        ch = input("Enter choice: ")

        if ch == '1': dataset_overview()
        elif ch == '2': statistics()
        elif ch == '3': univariate()
        elif ch == '4': bivariate()
        elif ch == '5': multivariate()
        elif ch == '6': category_analysis()
        elif ch == '7': region_analysis()
        elif ch == '8': missing()
        elif ch == '9': outliers()
        elif ch == '10': correlation()
        elif ch == '11': regression()
        elif ch == '12': evaluation()
        elif ch == '13': break
        else: print("Invalid Choice")

        pause()

menu()
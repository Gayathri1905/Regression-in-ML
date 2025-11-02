import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load the synthetic dataset
df = pd.read_csv('synthetic_customer_data.csv')

# Create a proxy target variable for CLV
# Formula: CLV = TotalSpent * 1.1 - DaysSinceLastVisit * 2
df['CLV'] = df['TotalSpent'] * 1.1 - df['DaysSinceLastVisit'] * 2

# Select features for regression
features = ['Age', 'NumPurchases', 'AvgPurchaseValue', 'AvgSessionTimeMin', 'PagesPerSession', 'DaysSinceLastVisit']
X = df[features]
y = df['CLV']

# Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f'Mean Squared Error: {mse}')
print(f'R-squared: {r2}')
print('Coefficients:', model.coef_)
print('Intercept:', model.intercept_)
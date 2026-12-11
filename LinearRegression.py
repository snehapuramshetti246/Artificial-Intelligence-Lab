import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Monthly sales data
months = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]).reshape(-1, 1)

sales = np.array([10000, 12000, 15000, 14000, 18000, 20000,
                  22000, 21000, 25000, 27000, 30000, 32000])

# Create Linear Regression model
model = LinearRegression()

# Train the model
model.fit(months, sales)

# Predict sales
predicted_sales = model.predict(months)

# Print results
print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)

print("\nMonthly Sales Analysis:")
for i in range(12):
    print("Month", i+1, "Actual Sales:", sales[i],
          "Predicted Sales:", round(predicted_sales[i], 2))

# Predict next month sales
next_month = np.array([[13]])
future_sales = model.predict(next_month)

print("\nPredicted Sales for Month 13:", round(future_sales[0], 2))

# Plot graph
plt.scatter(months, sales, color='blue', label='Actual Sales')
plt.plot(months, predicted_sales, color='red', label='Regression Line')

plt.xlabel("Months")
plt.ylabel("Sales")
plt.title("Monthly Sales Analysis using Linear Regression")
plt.legend()
plt.grid()
plt.show()

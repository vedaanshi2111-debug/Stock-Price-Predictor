import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ==========================================
# PHASE 1: DATA ACQUISITION
# ==========================================
print("🔄 Step 1: Fetching Apple (AAPL) historical stock data...")
ticker = 'AAPL'
# Fetching 5 years of historical market data
data = yf.download(ticker, start='2021-01-01', end='2026-01-01')
data = data[['Close', 'Volume']].copy()

# ==========================================
# PHASE 2: FEATURE ENGINEERING
# ==========================================
print("⚙️ Step 2: Engineering historical features...")
# Shift data to use past performance as predictors for today's price
data['Prev_Close'] = data['Close'].shift(1)  
data['5_Day_MA'] = data['Close'].rolling(window=5).mean().shift(1)  
data['Prev_Volume'] = data['Volume'].shift(1)  

# Target is today's closing price
data['Target'] = data['Close']

# Drop NaN rows created by the rolling/shifting windows
data.dropna(inplace=True)

# Separate features (X) and target (y)
X = data[['Prev_Close', '5_Day_MA', 'Prev_Volume']]
y = data['Target']

# ==========================================
# PHASE 3: CHRONOLOGICAL DATA SPLIT
# ==========================================
print("✂️ Step 3: Splitting data into Train and Test sets...")
split_ratio = 0.8
split_index = int(len(X) * split_ratio)

X_train, X_test = X[:split_index], X[split_index:]
y_train, y_test = y[:split_index], y[split_index:]

# ==========================================
# PHASE 4: MODEL TRAINING
# ==========================================
print("🧠 Step 4: Training the Linear Regression model...")
model = LinearRegression()
model.fit(X_train, y_train)

# ==========================================
# PHASE 5: EVALUATION
# ==========================================
print("📊 Step 5: Generating predictions and evaluating performance...")
y_pred = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n" + "="*40)
print(f"📈 --- {ticker} Predictor Results ---")
print(f"Root Mean Squared Error (RMSE): ${rmse:.2f}")
print(f"R-squared (R2) Score: {r2:.4f}")
print("="*40 + "\n")

# ==========================================
# PHASE 6: VISUALIZATION
# ==========================================
print("📉 Step 6: Rendering the trend visualization chart...")
plt.figure(figsize=(14, 7))
plt.plot(y_test.index, y_test.values, label='Actual Price', color='royalblue', linewidth=1.5)
plt.plot(y_test.index, y_pred, label='Predicted Price', color='crimson', linestyle='--', linewidth=1.5)
plt.title(f'{ticker} Stock Price Prediction vs Actual (Test Set)', fontsize=14)
plt.xlabel('Date', fontsize=12)
plt.ylabel('Stock Price ($)', fontsize=12)
plt.legend(fontsize=12)
plt.grid(True, linestyle=':', alpha=0.6)
plt.show()
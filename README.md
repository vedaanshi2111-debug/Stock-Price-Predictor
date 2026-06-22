# Stock Price Predictor - Codec Technologies AI Internship

This repository contains the source code and implementation for the **Stock Price Predictor** project, developed to fulfill the project requirements for the **1-Month Artificial Intelligence Internship** at Codec Technologies.

---

 Project Overview

The objective of this project is to build a machine learning model that forecasts tomorrow's closing price of an asset based on its historical market sequences. Since stock prices are highly sequential, the project treats this as a time-series regression problem. 

Rather than treating days in isolation, the model is engineered with historical context windows and rolling statistics to track market momentum realistically.

---

 Features & Engineering

- **Historical Context Inputs:** Utilizes lagging data structures like `Prev_Close` (Yesterday's Closing Price) and `Prev_Volume` to give the model immediate historical anchoring.
- **Technical Indicator Integration:** Incorporates a rolling `5_Day_MA` (Moving Average) feature to capture short-term price momentum and smoothed trend lines.
- **Chronological Data Splitting:** To maintain true time-series validity and prevent data leakage (cheating by looking into the future), the data is strictly split sequentially (80% training, 20% testing) rather than using a randomized shuffle split.

---

 Technology Stack & Dependencies

- **Data Retrieval:** `yfinance` (Yahoo Finance API)
- **Data Wrangling:** `pandas`, `numpy`
- **Machine Learning Engine:** `scikit-learn` (Linear Regression)
- **Data Visualization:** `matplotlib`

---

Local Environment Setup & Execution

### 1. Prerequisites
Make sure you have Python 3.8+ installed on your system.

### 2. Install Required Dependencies
Open your VS Code terminal and install the required Python packages:
```bash
pip install pandas numpy yfinance scikit-learn matplotlib
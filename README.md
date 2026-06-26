# Social Signals and Algorithmic Trading of Bitcoin

## Overview

This repository contains the implementation of the research paper **"Social signals and algorithmic trading of Bitcoin"** by David Garcia and Frank Schweitzer. The paper explores the relationship between social signals and the price of Bitcoin, and demonstrates how these signals can be leveraged to design profitable algorithmic trading strategies.

The central idea is that social media sentiment and other digital traces of human behavior, such as search trends, transaction volumes, and emotional valence, can provide actionable insights for trading cryptocurrencies like Bitcoin. By combining economic signals with social signals, the authors develop a quantitative framework that enables the prediction of Bitcoin price movements and the design of effective trading algorithms.

This repository provides a Python implementation using PyTorch to replicate the methods and insights introduced in the paper.

---

## Key Concepts

The paper integrates **economic signals** and **social signals** to predict Bitcoin price movements:

1. **Economic Signals:**
   - **Exchange Volume:** The volume of Bitcoin traded in USD.
   - **Price Fluctuations:** Changes in the price of Bitcoin.
   - **Bitcoin Adoption:** The rate at which Bitcoin technology is adopted.
   - **Bitcoin Transaction Volume:** The total volume of Bitcoin transactions.

2. **Social Signals:**
   - **Search Trends:** The frequency of Bitcoin-related searches on the web.
   - **Tweet Volume:** The number of tweets mentioning Bitcoin.
   - **Emotional Valence:** The sentiment expressed in Bitcoin-related tweets.
   - **Opinion Polarization:** The divergence of opinions expressed in social media.

### Insights from the Paper

- Increases in **opinion polarization** and **exchange volume** tend to precede rising Bitcoin prices.
- Positive **emotional valence** precedes increases in opinion polarization and exchange volume.
- These patterns can be exploited to design **algorithmic trading strategies** that yield significant profits.

---

## Repository Structure

This repository contains the following components:

```
├── data/
│   ├── economic_signals.csv    # Preprocessed economic signals data
│   ├── social_signals.csv      # Preprocessed social signals data
│   └── combined_data.csv       # Merged dataset for analysis
├── models/
│   ├── lstm_model.py           # LSTM model for time-series prediction
│   ├── sentiment_analysis.py   # Sentiment analysis module for tweets
│   └── trading_strategy.py     # Implementation of the trading strategy
├── notebooks/
│   ├── data_preprocessing.ipynb # Notebook for data preprocessing and feature engineering
│   ├── exploratory_analysis.ipynb # Exploratory data analysis
│   └── model_training.ipynb    # Model training and evaluation
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
└── LICENSE                     # License file
```

---

## Code Description

The Python code provided in this repository implements the following steps:

1. **Data Collection and Preprocessing:**
   - Collect economic and social signals related to Bitcoin from various sources such as Twitter, Google Trends, and Bitcoin exchange platforms.
   - Preprocess the data to clean and normalize it for analysis.

2. **Exploratory Data Analysis:**
   - Analyze the relationship between social signals, economic signals, and Bitcoin price movements.
   - Visualize correlations and temporal patterns.

3. **Sentiment Analysis:**
   - Perform sentiment analysis on Bitcoin-related tweets to extract emotional valence and opinion polarization.
   - Use pre-trained natural language processing models for accurate sentiment scoring.

4. **Time-Series Prediction:**
   - Train a Long Short-Term Memory (LSTM) neural network to predict future Bitcoin prices based on the processed signals.
   - Fine-tune the model to maximize predictive accuracy.

5. **Algorithmic Trading Strategy:**
   - Develop and test a trading strategy based on the insights from the paper.
   - Simulate trading using historical data and evaluate profitability using key metrics (e.g., returns, Sharpe ratio, drawdown).

---

## Getting Started

### Prerequisites

Ensure you have Python 3.8+ installed. Install the required dependencies:

```bash
pip install -r requirements.txt
```

### Usage

1. **Preprocessing Data:**
   Use the `data_preprocessing.ipynb` notebook to clean and preprocess the raw data.

2. **Exploratory Analysis:**
   Run `exploratory_analysis.ipynb` to visualize and understand the relationships in the data.

3. **Training the Model:**
   Use `model_training.ipynb` to train the LSTM model on the dataset.

4. **Running the Trading Strategy:**
   Execute `trading_strategy.py` to simulate Bitcoin trading based on the trained model's predictions.

---

## Results

The implementation replicates the key findings of the paper, demonstrating that:

- **Social signals** such as emotional valence and opinion polarization have a predictive impact on Bitcoin price movements.
- A trading strategy based on these insights can achieve **high profitability** while accounting for risk and trading costs.

Specific performance metrics (e.g., annualized return, Sharpe ratio) are provided in the `model_training.ipynb` notebook.

---

## Contributions

You are welcome to contribute to this project by:

- Improving the codebase or documentation.
- Adding new data sources or features.
- Experimenting with alternative machine learning models.

To contribute, please fork the repository and submit a pull request with your changes.

---

## References

- **Original Paper:** [Social signals and algorithmic trading of Bitcoin](https://arxiv.org/pdf/1506.01513v2) by David Garcia and Frank Schweitzer.
- **Citation:**
  ```
  @article{garcia2015social,
    title={Social signals and algorithmic trading of Bitcoin},
    author={Garcia, David and Schweitzer, Frank},
    journal={arXiv preprint arXiv:1506.01513},
    year={2015}
  }
  ```

---

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.
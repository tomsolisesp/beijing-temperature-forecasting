# Is a neural network worth using to forecast monthly temperatures in Beijing?

**Tomás Solís**

To estimate next January’s average temperature, a simple starting point is last January’s average. I tested how much a recurrent neural network improves on that seasonal baseline.

![Observed monthly mean temperatures and one-month RNN forecasts in the Beijing test period](temperature-forecast.png)

## What I found

During validation, the simple RNN reduced one-month mean absolute error (MAE) from 1.00 °C to 0.79 °C. When I tested it on the last 65 months of the series, that advantage nearly disappeared.

| Forecast horizon | Selected network | Network test MAE | Seasonal baseline test MAE |
|---|---|---:|---:|
| Next month | Simple RNN | 1.23 °C | 1.24 °C |
| Next seven months | LSTM | 1.31 °C | 1.27 °C |

The seven-month error covers all seven values in each forecast. I would start with the seasonal baseline: it is easy to explain, and the RNN’s one-month advantage was only 0.01 °C in this test period. I would repeat the comparison across several periods before choosing a more complex model.

## How I compared the models

I used daily temperature data from Open-Meteo for Beijing from 1990 through 2025 to calculate 432 monthly means. I split them chronologically into training (70%), validation (15%), and test (15%) sets. I fitted the scaler on training data and used 36-month windows to compare a simple RNN, an LSTM, and a GRU. The study covers one city and uses past temperatures as its only input.

[Explore the notebook](temperature-forecasting.ipynb) · [Open in Google Colab](https://colab.research.google.com/github/tomsolisesp/beijing-temperature-forecasting/blob/main/temperature-forecasting.ipynb) · [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)

## Running the notebook

Open the notebook in Google Colab and run the cells in order with internet access to retrieve the weather data. The notebook records the library versions and uses a random seed of 28.

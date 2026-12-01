# ¿Vale la pena usar una red neuronal para pronosticar la temperatura en Pekín?

**Tomás Solís**

Si quiero estimar la temperatura media del próximo enero, puedo partir usando la de enero del año anterior. En este proyecto evalué cuánto aporta entrenar una red neuronal cuando ya existe esa referencia estacional.

![Temperaturas medias mensuales de Pekín y predicciones de la RNN para el mes siguiente durante el período de prueba](pronostico.png)

## Qué encontré

En validación, la RNN simple redujo el error absoluto medio a un mes de 1,00 a 0,79 °C. Al evaluarla en los últimos 65 meses de la serie, la ventaja prácticamente desapareció. Esta es la comparación en ese período de prueba.

| Pronóstico | Red seleccionada | Error medio absoluto de la red | Error medio absoluto de la referencia |
|---|---|---:|---:|
| Siguiente mes | RNN simple | 1,23 °C | 1,24 °C |
| Próximos siete meses | LSTM | 1,31 °C | 1,27 °C |

Para siete meses, el error resume los siete valores de cada pronóstico. Si tuviera que elegir un método con estos resultados, partiría con la referencia estacional. Es fácil de explicar y la ventaja de la RNN a un mes fue pequeña. Antes de justificar su uso, repetiría la comparación en varios períodos para ver si la mejora se mantiene.

## Cómo hice la comparación

Usé temperaturas diarias de Open-Meteo para Pekín entre 1990 y 2025 y calculé 432 promedios mensuales. Separé los datos en orden cronológico para entrenamiento (70 %), validación (15 %) y prueba (15 %). Ajusté el escalado con el período de entrenamiento y usé ventanas de 36 meses para comparar RNN, LSTM y GRU. El estudio cubre una ciudad y usa únicamente temperaturas pasadas.

[Ver el análisis y el código en Python](temperaturas.ipynb) · [Fuente de datos, Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)

## Ejecutar en Google Colab

Descarga el notebook y ábrelo en Google Colab. Ejecuta las celdas en orden con conexión a internet para descargar los datos. El notebook registra las versiones usadas y fija la semilla de entrenamiento en 28.

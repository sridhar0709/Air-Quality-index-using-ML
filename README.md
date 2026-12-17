# Air quality regression lab

Run **python -m pip install -r requirements.txt**, **python -m unittest** and **python -m streamlit run app.py** from this directory.

The app supplies 500 synthetic records and accepts a numeric CSV with PM2.5, PM10, NO2, SO2, CO, O3, Temperature, Humidity and AQI. Keep sensor units consistent and sort chronologically. No cloud key or downloaded model is required.

Training uses the first 80% of rows. The final 20% measure mean absolute error against a training-median baseline. Inputs are contemporaneous, so this estimates the supplied index and does not forecast future conditions. The synthetic relationship is invented for demonstration. Evaluate separately by station and season before drawing conclusions about real data.

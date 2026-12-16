
# Function to predict the price of one smartphone
def predict_price(model, phone_data):

    # Predict the price using the smartphone specifications
    predicted_price = model.predict(phone_data)

    # Return the predicted price
    return predicted_price[0]


# Function to predict prices of multiple smartphones
def predict_csv_prices(model, phone_data):

    # Predict prices for all smartphones in the data
    predicted_prices = model.predict(phone_data)

    # Return all predicted prices
    return predicted_prices

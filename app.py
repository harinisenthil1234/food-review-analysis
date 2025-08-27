from flask import Flask, request, render_template
from textblob import TextBlob

app = Flask(__name__)

# Home route → shows the form
@app.route('/')
def home():
    return render_template('index.html')

# Predict route → processes the review
@app.route('/predict', methods=['POST'])
def predict():
    review = request.form['review']
    analysis = TextBlob(review)
    polarity = analysis.sentiment.polarity

    # Define a threshold for Neutral
    threshold = 0.25  # increase for better accuracy on borderline cases

    if polarity > threshold:
        sentiment = "Positive 😊"
    elif polarity < -threshold:
        sentiment = "Negative 😞"
    else:
        sentiment = "Neutral 😐"

    # Pass values to result.html
    return render_template('result.html', review=review, sentiment=sentiment)

if __name__ == "__main__":
    app.run(debug=True)

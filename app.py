from flask import Flask, request, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array
import numpy as np
import os

app = Flask(__name__)

# Load trained model
model = load_model("cifake_model.keras")

# Class labels
class_names = ["FAKE", "REAL"]

# Create static folder if it doesn't exist
os.makedirs("static", exist_ok=True)

# ---------------- HOME PAGE ----------------
@app.route('/')
def home():
    return render_template("index.html")

# ---------------- PREDICTION ----------------
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Check image exists
        if 'image' not in request.files:
            return render_template(
                "index.html",
                error="No image uploaded"
            )

        file = request.files['image']

        if file.filename == '':
            return render_template(
                "index.html",
                error="Please select an image"
            )

        # Save uploaded image
        img_path = os.path.join("static", "uploaded.jpg")
        file.save(img_path)

        # Load and preprocess image
        img = load_img(img_path, target_size=(32, 32))
        img = img_to_array(img)
        img = np.expand_dims(img, axis=0)

        # Prediction
        prediction = model.predict(img)

        predicted_class = class_names[np.argmax(prediction)]
        confidence = round(float(np.max(prediction)) * 100, 2)

        return render_template(
            "index.html",
            prediction=predicted_class,
            confidence=confidence,
            image_path=img_path
        )

    except Exception as e:
        return render_template(
            "index.html",
            error=str(e)
        )

# ---------------- RUN APP ----------------
if __name__ == "__main__":
    app.run(debug=True)
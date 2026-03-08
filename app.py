from flask import Flask, render_template, request, jsonify
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

app = Flask(__name__)

# Load trained model
model = load_model("model/malaria_model.h5")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    file = request.files["file"]

    img = Image.open(file)
    img = img.resize((224,224))
    img = np.array(img)/255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)[0][0]

    confidence = round(float(prediction)*100,2)

    if prediction > 0.5:

        result_text = "Malaria Detected"

        description = "The blood smear image indicates presence of malaria parasites in red blood cells. Medical consultation is recommended."

    else:

        result_text = "No Malaria Detected"

        description = "The analyzed blood smear image does not show signs of malaria parasites. However laboratory confirmation is recommended."

    return jsonify({
        "result": result_text,
        "confidence": confidence,
        "description": description
    })


if __name__ == "__main__":
    app.run(debug=True)
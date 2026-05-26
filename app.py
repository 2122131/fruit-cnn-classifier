from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import base64

app = Flask(__name__)

model = tf.keras.models.load_model("fruit_cnn_model.h5")
categories = ["苹果 Apple", "香蕉 Banana", "橙子 Orange"]
IMG_SIZE = 100

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['image']
    img_bytes = file.read()
    img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img).astype('float32') / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)[0]

    results = []
    for i, cat in enumerate(categories):
        results.append({
            "category": cat,
            "probability": round(float(predictions[i]) * 100, 2)
        })
    results.sort(key=lambda x: x['probability'], reverse=True)

    img_base64 = base64.b64encode(img_bytes).decode('utf-8')

    return jsonify({
        "predictions": results,
        "image_base64": img_base64
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
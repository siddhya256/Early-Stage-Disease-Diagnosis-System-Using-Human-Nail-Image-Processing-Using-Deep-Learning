import os
import numpy as np
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.vgg16 import preprocess_input

app = Flask(__name__)

# Upload folder
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load trained model
model = load_model('Vgg-16-nail-disease.h5')

# Class labels (17 classes)
index = [
    'Darlier disease',
    'Muehrcke_s lines',
    'alopecia areata',
    'beau_s lines',
    'bluish nail',
    'clubbing',
    'eczema',
    'half and half nails',
    'lindsay_s nails',
    'koilonychia',
    'leukonychia',
    'onycholysis',
    'pale nail',
    'red lunula',
    'splinter hemorrage',
    'terry_s nail',
    'white nail',
    'yellow nails'
]

# ---------------- ROUTES ---------------- #

@app.route('/')
def index_page():
    return render_template('index.html')

@app.route('/about')
def about_page():
    return render_template('about.html')

@app.route('/nail')
def nail_home():
    return render_template('nailhome.html')

@app.route('/predict')
def predict_page():
    return render_template('nailpred.html')

@app.route('/predict_result', methods=['POST'])
def predict_result():
    if 'file' not in request.files:
        return "No file uploaded"

    file = request.files['file']
    if file.filename == '':
        return "No selected file"

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    # Load and preprocess image
    img = image.load_img(filepath, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    img_data = preprocess_input(x)

    # Predict
    pred = model.predict(img_data)
    result_index = np.argmax(pred, axis=1)[0]
    prediction = index[result_index]

    return render_template(
        'nailpred.html',
        prediction_text=f"The Person is diagnosed with {prediction} Nail Disease"
    )

# ---------------- RUN APP ---------------- #
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080, debug=True)

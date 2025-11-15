from flask import Flask, render_template, request, redirect, url_for
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from werkzeug.utils import secure_filename
import numpy as np
import os


app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'              
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load trained model (use your path)
model = load_model(r'C:\Users\VAISHALI\Downloads\brain\archive (3)\brain_tumor_model15.h5')
CLASS_NAMES = ['Glioma Tumor', 'Meningioma Tumor', 'No Tumor', 'Pituitary Tumor']

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return redirect(request.url)

    file = request.files['file']
    if file.filename == '':
        return redirect(request.url)

    if file:
        # use secure filename to avoid bad chars
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Preprocess image for model
        img = image.load_img(filepath, target_size=(150, 150))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0

        # Predict
        preds = model.predict(img_array)
        predicted_class = CLASS_NAMES[np.argmax(preds)]
        confidence = round(float(np.max(preds) * 100), 2)

        # Build correct static URL (IMPORTANT)
        img_url = url_for('static', filename=f'uploads/{filename}')

        return render_template('result.html',
                               prediction=predicted_class,
                               confidence=confidence,
                               img_path=img_url)

if __name__ == '__main__':
    app.run(debug=True)

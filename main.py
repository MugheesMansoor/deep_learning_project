from flask import Flask, request, render_template, redirect, url_for, session

import tensorflow as tf
import numpy as np
import os
import uuid
import json
from werkzeug.utils import secure_filename
from PIL import Image
from datetime import datetime
import google.generativeai as genai
import matplotlib.pyplot as plt
from google.protobuf.message import Message
import cv2
import base64


# === Config ===
app = Flask(__name__)
app.secret_key = 'supersecretkey'
UPLOAD_FOLDER = 'static'
JSON_LOG_FILE = 'chatbot_logs.json'
USER_DB_FILE = 'users.json'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# === Gemini API Setup ===
genai.configure(api_key="AIzaSyB0z0o_sKnN3ZHMFE0bWByyDTZY58z0B0o")
vision_model = genai.GenerativeModel("gemini-1.5-flash")

# === Model ===
class_names = ['bad_quality', 'empty_background', 'good_quality']
IMAGE_SIZE = 255

def custom_loss_function():
    return tf.keras.losses.SparseCategoricalCrossentropy(reduction='mean')

model = tf.keras.models.load_model(
    r'C:\Users\Haider Ali\PycharmProjects\fyp_project\tf_resnet34_lemon_model.h5',
    custom_objects={'SparseCategoricalCrossentropy': custom_loss_function}
)

# === Grad-CAM ===
def get_gradcam_heatmap(img_array, model, class_index, last_conv_layer_name="conv5_block3_out"):
    # Build Grad-CAM model
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)

        # ✅ Ensure predictions is a tensor
        predictions = tf.convert_to_tensor(predictions)

        # Target class score
        loss = predictions[:, class_index]

    # Compute gradients
    grads = tape.gradient(loss, conv_outputs)

    # Global average pooling of gradients
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Weighted sum of activations
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)

    # Normalize heatmap
    heatmap = np.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + tf.keras.backend.epsilon())

    return heatmap.numpy()


# === Utilities ===
def predict(img):
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)
    predictions = model.predict(img_array)
    predicted_class_idx = np.argmax(predictions[0])
    predicted_class = class_names[predicted_class_idx]
    confidence = round(100 * np.max(predictions[0]), 2)

    heatmap_base64 = None
    # Removed the conditional to generate Grad-CAM for any predicted class
    heatmap = get_gradcam_heatmap(img_array, model, predicted_class_idx)
    heatmap = cv2.resize(heatmap, (img.size[0], img.size[1]))
    heatmap = np.uint8(255 * heatmap)
    heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    superimposed_img = cv2.addWeighted(np.array(img), 0.6, heatmap_colored, 0.4, 0)
    _, buffer = cv2.imencode('.png', superimposed_img)
    heatmap_base64 = base64.b64encode(buffer).decode('utf-8')

    return predicted_class, confidence, heatmap_base64

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'png', 'jpg', 'jpeg'}

def append_to_json_file(entry, filename):
    if os.path.exists(filename):
        with open(filename, 'r') as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = []
    else:
        data = []

    data.append(entry)
    with open(filename, 'w') as f:
        json.dump(data, f, indent=4)

def load_users():
    if os.path.exists(USER_DB_FILE):
        with open(USER_DB_FILE, 'r') as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                return {}
    return {}

def save_users(users):
    with open(USER_DB_FILE, 'w') as f:
        json.dump(users, f, indent=4)

# === Routes ===
@app.route('/')
def index():
    if 'username' not in session:
        return redirect(url_for('login'))
    return render_template('index.html', message='Upload an image')

@app.route('/', methods=['POST'])
def upload_file():
    if 'username' not in session:
        return redirect(url_for('login'))

    if 'file' not in request.files:
        return render_template('index.html', message='No file part')

    file = request.files['file']
    if file.filename == '':
        return render_template('index.html', message='No selected file')

    if file and allowed_file(file.filename):
        filename = str(uuid.uuid4()) + "_" + secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        img = tf.keras.preprocessing.image.load_img(filepath, target_size=(IMAGE_SIZE, IMAGE_SIZE))
        predicted_class, confidence, heatmap_base64 = predict(img)

        return render_template('index.html',
                               image_path=filepath,
                               actual_label=predicted_class,
                               predicted_label=predicted_class,
                               confidence=confidence,
                               gradcam_image=heatmap_base64)  # <-- Fixed variable name here

@app.route('/describe', methods=['POST'])
def describe():
    if 'username' not in session:
        return redirect(url_for('login'))

    image_path = request.form['image_path']
    try:
        image = Image.open(image_path)
        response = vision_model.generate_content([
            "Describe the crop issue in this image:",
            image
        ])
        ai_text = response.text
        description_lines = [line.strip() for line in ai_text.strip().split('\n') if line.strip()]

        log_entry = {
            "image_path": image_path,
            "description": description_lines,
            "timestamp": datetime.now().isoformat(),
            "user": session.get("username")
        }
        append_to_json_file(log_entry, JSON_LOG_FILE)

    except Exception as e:
        description_lines = [f"Error processing image: {str(e)}"]

    return render_template('index.html',
                           image_path=image_path,
                           ai_description="\n".join(description_lines))

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        users = load_users()
        username = request.form['username']
        password = request.form['password']

        if username in users:
            return 'Username already exists. Go back and choose another one.'

        users[username] = {'password': password}
        save_users(users)
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        users = load_users()
        username = request.form['username']
        password = request.form['password']

        if username in users and users[username]['password'] == password:
            session['username'] = username
            return redirect(url_for('index'))
        return 'Invalid credentials. Try again.'
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('username', None)
    return redirect(url_for('login'))

# === Run App ===
if __name__ == '__main__':
    app.run(debug=True)
# Smart Agriculture AI 🌱

This project uses AI to detect diseases in fruits and vegetables,
supporting smart agriculture solutions.

## Features
✔ Disease detection  
✔ Healthy vs rotten classification  
✔ Quantized TFLite model for lightweight deployment  
✔ Ready for edge and mobile applications

## Project Structure


smart-agriculture-ai/
│
├── models/
│ ├── quantized_model.tflite
│ └── labels.txt
│
├── notebooks/
│ └── training_notebook.ipynb
│
├── src/
│ ├── utils.py
│ └── predict.py
│
└── README.md


## Usage

Load and predict:

```python
from utils import preprocess_image, predict_image, load_labels
import tensorflow as tf

interpreter = tf.lite.Interpreter(model_path="models/quantized_model.tflite")
interpreter.allocate_tensors()

img = preprocess_image("test.jpg")
output = predict_image(interpreter, img)

labels = load_labels("models/labels.txt")
print("Prediction:", labels[np.argmax(output)])
Technologies

TensorFlow

TensorFlow Lite

Python

Deep Learning

Smart Agriculture AI
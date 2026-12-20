# Orange Fruit Disease Classification

## Ringkasan

Proyek klasifikasi gambar untuk mendeteksi kondisi buah jeruk ke dalam 3 kelas: **Citrus Canker**, **Healthy**, dan **Melanose**. Model dibangun menggunakan TensorFlow/Keras dengan arsitektur CNN kustom, dilatih pada dataset dari Kaggle, dan diekspor ke tiga format: SavedModel, TFLite, dan TensorFlow.js.

## Struktur Repositori

```
submission
├── tfjs_model/          # Model TensorFlow.js (model.json + 13 shard .bin)
├── tflite/
│   ├── model.tflite     # Model TFLite
│   └── label.txt        # Daftar label kelas
├── saved_model/         # Model TensorFlow SavedModel
│   ├── saved_model.pb
│   └── variables/
├── notebook.ipynb       # Notebook pelatihan & ekspor model
├── README.MD
└── requirements.txt
```

## Daftar Kelas

| ID | Kelas          | Keterangan                  |
|----|----------------|-----------------------------|
| 0  | citrus canker  | Penyakit kanker jeruk        |
| 1  | healthy        | Buah jeruk sehat             |
| 2  | melanose       | Penyakit melanose pada jeruk |

## Dataset

- **Sumber:** [mohammedarfathr/orange-fruit-daatset](https://www.kaggle.com/datasets/mohammedarfathr/orange-fruit-daatset) via Kaggle
- **Total gambar:** 8.600 (citrus canker: 3.000, healthy: 3.000, melanose: 2.600)
- **Split:** Train 70% / Validasi 15% / Test 15% (stratified)

## Arsitektur Model

CNN kustom dengan input `224×224×3`:

- 3 blok Conv2D + BatchNormalization + ReLU + MaxPooling
- Dropout (0.3) → Flatten → Dense(128, ReLU) → Dropout (0.4) → Dense(3, Softmax)
- Total parameter: ~12,9 juta (~49 MB)

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate       # Windows
pip install -r requirements.txt
```

## Menjalankan Notebook

```bash
jupyter notebook notebook.ipynb
```

Notebook mencakup: pemuatan dataset, preprocessing, pelatihan model, evaluasi (classification report & confusion matrix), dan ekspor ke SavedModel / TFLite / TensorFlow.js.

## Inferensi

### TFLite

```python
import tensorflow as tf
import numpy as np
from PIL import Image

interpreter = tf.lite.Interpreter(model_path='tflite/model.tflite')
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

img = Image.open('gambar.jpg').resize((224, 224))
img_array = np.array(img, dtype=np.float32) / 255.0
img_array = np.expand_dims(img_array, axis=0)

interpreter.set_tensor(input_details[0]['index'], img_array)
interpreter.invoke()
output = interpreter.get_tensor(output_details[0]['index'])

labels = ['citrus canker', 'healthy', 'melanose']
print(f"Prediksi: {labels[np.argmax(output)]}")
```

### SavedModel

```python
import tensorflow as tf
model = tf.saved_model.load('saved_model/')
```

## Dependensi

Lihat `requirements.txt`. Library utama:

- `tensorflow==2.21.0`
- `tensorflowjs==3.18.0`
- `scikit-learn==1.6.1`
- `kagglehub==0.3.12`

## Kredit

- Dataset: [mohammedarfathr/orange-fruit-daatset](https://www.kaggle.com/datasets/mohammedarfathr/orange-fruit-daatset)

## 🌿 Plant Disease Detector

An AI-powered image classification system that detects plant leaf diseases and suggests remedies. Built with **PyTorch** and **Streamlit**, this tool helps farmers, gardeners, and researchers identify plant health issues from uploaded images.

---

### 📸 Demo

![App Screenshot](assets/sample_images/demo_screenshot.png)  
*Upload a leaf image and get instant diagnosis with remedy suggestions.*

---

### 🧠 Features

- 🔍 Detects multiple plant diseases using deep learning
- 🧪 Trained on the PlantVillage dataset
- 📊 Evaluation metrics: accuracy, loss curves, confusion matrix
- 🌐 Streamlit web app for real-time predictions
- 🧰 Modular codebase with CLI support
- 📦 Model export to ONNX or TorchScript (optional)

---

### 🗂️ Project Structure

```
plant-disease-detector/
├── app.py                 # Streamlit web interface
├── assets/                # Sample images and trained model
│   ├── sample_images/
│   └── trained_model/
├── data_loader.py         # Dataset loading and preprocessing
├── evaluate.py            # Model evaluation tools
├── export_model.py        # Optional model export
├── model.py               # CNN or transfer learning model
├── predict.py             # Inference logic
├── requirements.txt       # Dependencies
├── data/                  # Training datasets
├── train.py               # Training pipeline
└── README.md              # Project documentation
```

---

### ⚙️ Installation

1. **Clone the repo**:
   ```bash
   git clone git@github.com:udofia2/plant-disease-detector.git
   cd plant-disease-detector
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Download and prepare dataset**:
   - Get the [PlantVillage dataset](https://www.kaggle.com/datasets/mohitsingh1804/plantvillage)
   - Place it in `data/`

---

### 🏋️ Train the Model

```bash
python train.py
```

Model checkpoints will be saved in `assets/trained_model/`.

---

### 🔍 Run Predictions

```bash
python predict.py --image temp_upload.jpg
```

---

### 🌐 Launch the Web App

```bash
streamlit run app.py
```

Upload a leaf image and view the predicted disease class and remedy.

---

### 📊 Evaluate the Model

```bash
python evaluate.py
```

Generates accuracy/loss plots and confusion matrix.

---

### 📤 Export the Model (Optional)

```bash
python export_model.py
```

Exports to ONNX or TorchScript for deployment.

---

### 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first to discuss what you’d like to change.

---

### 📄 License

This project is licensed under the MIT License.

---

Would you like a badge section (e.g., Python version, license, last updated) or a GitHub Actions CI workflow added to the README? I can generate that next.
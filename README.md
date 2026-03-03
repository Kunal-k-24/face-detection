# 👤 ArcFace: Reference Person Search

A high-accuracy face matching and identification system built with **Python**, **Streamlit**, and the **InsightFace** library (ArcFace). This application allows users to upload a reference image of a person and search for that specific individual within a second "search" image which may contain multiple people.

## 🚀 Features

- **Reference-based Search:** Specifically designed to find a "Target" person in complex scenes.
- **State-of-the-Art Accuracy:** Uses the **ArcFace (ResNet-50)** deep learning model for facial feature extraction.
- **Multi-Face Detection:** Simultaneously detects and analyzes every face in the search image.
- **Robust Alignment:** Performs 5-point facial landmark detection and affine transformation for precise matching even with head tilts.
- **Visual Feedback:** 
  - **Green Bounding Boxes:** Confirmed match for the reference person.
  - **Red Bounding Boxes:** Other individuals (no match).
  - **Real-time Scoring:** Similarity scores displayed directly on the image.
- **Data Transparency:** View raw 512-dimensional embeddings, coordinates, and aligned face crops for every detection.

## 🛠️ Technical Stack

- **Python 3.10+**
- **InsightFace:** Deep learning library for face analysis.
- **OpenCV:** Image processing and visualization.
- **Streamlit:** Modern web interface for the dashboard.
- **ONNX Runtime:** High-performance model inference.

## 📋 How It Works

1. **Preprocessing:** Converts images to BGR and handles multi-resolution detection (320px to 1024px).
2. **Feature DNA:** Extracts a unique 512-dimensional numerical vector (embedding) for each face.
3. **Comparison:** Uses **Cosine Similarity** to compare the reference embedding against all search embeddings.
4. **Thresholding:** Uses an industry-standard threshold of **0.5** for high-confidence matching.

## ⚙️ Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Kunal-k-24/face-detection.git
   cd face-detection
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install opencv-python numpy pillow streamlit insightface onnxruntime
   ```

## 🏃 Usage

Run the Streamlit application:

```bash
streamlit run app.py
```

*Note: On the first run, the app will automatically download the pre-trained `buffalo_l` models (~150MB).*

## 📄 Project Structure

- `app.py`: Main application logic and Streamlit UI.
- `venv/`: Python virtual environment (gitignored in production).
- `.insightface/`: Directory where pre-trained models are stored.

---
**Developed by [Kunal](https://github.com/Kunal-k-24)**

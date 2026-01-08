# Digital Botox - Facial Wrinkle Reduction

A Python-based image processing application that reduces the appearance of facial wrinkles using traditional computer vision techniques. No deep learning required!

## 🎯 Features

- **Eye Area Processing**: Removes crow's feet and under-eye wrinkles
- **Forehead Smoothing**: Reduces horizontal forehead lines and glabella (frown) lines  
- **Lip Region Detection**: Detects and processes nasolabial folds
- **Natural Results**: Preserves skin texture while reducing wrinkle visibility

## 🛠️ Technologies Used

- **OpenCV** - Image processing and face/eye detection (Haar Cascades)
- **NumPy** - Numerical operations and array manipulation
- **Python 3.x** - Core programming language

## 📦 Installation

1. Clone the repository:
```bash
git clone https://github.com/beyzayilmaz9/digital-botox.git
cd digital-botox
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## 🚀 Usage

### Full Pipeline (All Regions)
```bash
cd src
python main.py ../face_1.jpeg ../output.jpg
```

### Individual Modules

**Eye wrinkle removal only:**
```bash
python eye_wrinkle_remover.py input.jpg output.jpg
```

**Forehead wrinkle removal only:**
```bash
python fh_botox.py input.jpg output.jpg
```

## 📁 Project Structure

```
digital-botox/
├── src/
│   ├── main.py                 # Main application - combines all modules
│   ├── eye_wrinkle_remover.py  # Crow's feet and under-eye processing
│   ├── fh_botox.py             # Forehead and glabella processing
│   ├── lip_detector.py             # Face and lip region detection
│   └── detect_image.py         # Detection visualization helper
├── requirements.txt
├── README.md
└── [sample images]
```

## 🔬 Module Details

### 1. Eye Wrinkle Remover (`eye_wrinkle_remover.py`)

Handles crow's feet (laugh lines) and under-eye wrinkle removal.

**Key Techniques:**
- **BlackHat Morphology**: Detects dark thin lines (wrinkles) on lighter background
- **LAB Color Space**: Processes only the L (lightness) channel to preserve skin color
- **Bilateral Filtering**: Smooths wrinkles while preserving edges
- **Skin Masking (YCrCb)**: Filters out hair/shadow regions to avoid over-processing

**Processing Zones:**
- Under-eye area (bags, fine lines)
- Outer eye corners (crow's feet) - only processes the outer side of each eye

---

### 2. Forehead & Glabella Processor (`fh_botox.py`)

Handles horizontal forehead lines and vertical frown lines between eyebrows.

**Key Techniques:**
- **MediaPipe Face Mesh**: Precise landmark detection for region isolation
- **Gabor Filtering**: Detects horizontal wrinkle patterns
- **Frequency Separation**: Separates texture from color for targeted smoothing
- **CLAHE Enhancement**: Improves wrinkle visibility before detection

**Processing Zones:**
- Upper forehead (horizontal lines)
- Glabella region (vertical frown lines - "11 lines")

---

### 3. Lip & Face Detector (`lip_detector.py`)

Provides face detection and lip region analysis for nasolabial fold processing.

**Key Techniques:**
- **Haar Cascades**: Fast face and feature detection
- **Contour Analysis**: Lip boundary detection
- **ROI Extraction**: Isolates specific facial regions

**Capabilities:**
- Face bounding box detection
- Lip region isolation
- Nasolabial fold area identification

---

### 4. Main Pipeline (`main.py`)

Orchestrates all modules for complete facial wrinkle reduction.

**Pipeline Steps:**
1. Load image and detect face
2. Apply forehead processing (fh_botox)
3. Apply eye area processing (eye_wrinkle_remover)
4. Apply lip region processing (detector)
5. Blend results and save output

## 📸 Sample Results

| Before | After |
|--------|-------|
| ![Face 1](face_1.jpeg) | ![Result 1](res_1.jpg) |
| ![Face 2](face_2.jpeg) | ![Result 2](res_2.jpg) |
| ![Face 3](face_3.jpeg) | ![Result 3](res_3.jpg) |


## 📄 License

This project is for educational purposes.

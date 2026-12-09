# SmartWaste AI
## AI-Based Waste Classification System Using Deep Learning

### Project Overview
SmartWaste AI is a deep learning image classification system.
It identifies six waste categories:
- Cardboard
- Glass
- Metal
- Paper
- Plastic
- Trash

### Dataset
Dataset: TrashNet
Original source: https://github.com/garythung/TrashNet
Total images after duplicate removal: 2,521

| Split | Images |
|---|---:|
| Training | 1,764 |
| Validation | 378 |
| Testing | 379 |
| Total | 2,521 |

### Deep Learning Models
1. Custom CNN
2. VGG16 with transfer learning
3. MobileNetV2 with transfer learning

### Model Performance
| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Custom CNN | 69.92% | 74.84% | 69.92% | 70.39% |
| VGG16 | 82.85% | 85.91% | 82.85% | 83.72% |
| MobileNetV2 | 84.17% | 84.68% | 84.17% | 84.30% |

### Model Efficiency
| Model | Size | Average inference time |
|---|---:|---:|
| Custom CNN | 1.33 MB | 34.73 ms |
| VGG16 | 57.74 MB | 35.88 ms |
| MobileNetV2 | 12.95 MB | 165.44 ms |

Measurements were obtained using a Google Colab Tesla T4 GPU.

### Technologies
- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
- Streamlit
- Google Colab

### Dashboard
The dashboard supports image uploads, model selection,
waste predictions, confidence scores, and model comparisons.
The public deployment link will be added after deployment.

### Installation
Install dependencies using: pip install -r requirements.txt
Run the dashboard using: streamlit run app.py

### Course Information
Course: IMJ41203 - Artificial Intelligence
Project: SmartWaste AI

### References
- https://github.com/garythung/TrashNet
- https://www.tensorflow.org/
- https://streamlit.io/
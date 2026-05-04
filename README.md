# Face Detection Comparison Framework

A comprehensive Python framework for comparing multiple face detection algorithms and neural networks. This project benchmarks 10 different face detection methods to help you choose the best approach for your use case.

## 📊 Features

Compares the following face detection models:

1. **Haar Cascade (Default)** - Classic cascade classifier
2. **Haar Cascade (Alt)** - Alternative variant
3. **Haar Cascade (Alt2)** - Second alternative variant  
4. **Haar Cascade (Alt3)** - Third alternative variant
5. **Profile Face Detection** - Detects both frontal and profile faces
6. **Eye Detection** - Identifies faces by detecting paired eyes
7. **Smile Detection** - Detects faces with visible smiles
8. **DNN (Deep Neural Network)** - Caffe-based SSD face detector
9. **YuNet** - OpenCV's latest face detection model
10. **YOLOv8** - State-of-the-art YOLO object detector (persons)

## 🎯 Performance Comparison

| Model | Detections | Time | Accuracy |
|-------|-----------|------|----------|
| **YuNet** ⭐ | 4 | 0.0325s | 26.67% |
| YOLOv8 | 3 | 5.1038s | 20.00% |
| DNN | 2 | 0.1774s | 13.33% |
| Haar Alt | 1 | 0.1396s | 6.67% |
| Haar Alt3 | 1 | 0.2621s | 6.67% |
| Profile | 1 | 0.4721s | 6.67% |
| Haar | 1 | 2.3447s | 6.67% |
| Smile Detection | 0 | 0.2156s | 0.00% |
| Eyes Detection | 0 | 0.2374s | 0.00% |
| Haar Alt2 | 0 | 0.2870s | 0.00% |

## 🚀 Quick Start

### Prerequisites

- Python 3.7+
- pip (Python package manager)

### Installation

1. **Clone the repository:**
```bash
git clone <repository-url>
cd FaceDetection
```

2. **Install dependencies:**
```bash
pip install opencv-python numpy ultralytics
```

### Running the Comparison

```bash
python main.py
```

The script will:
- Process the input image
- Run all 10 detection methods
- Generate annotated output images
- Display performance comparison results

## 📁 Project Structure

```
FaceDetection/
├── main.py                          # Main comparison script
├── README.md                         # This file
├── deploy.prototxt                  # DNN model config
├── res10_300x300_ssd_iter_140000.caffemodel  # DNN weights
├── face_detection_yunet_2023mar.onnx  # YuNet model
├── input/
│   └── hiddenfacesgroupphotos.jpg   # Sample input image
└── output/                          # Generated detection results
    ├── haar.jpg
    ├── haar_alt.jpg
    ├── haar_alt_tree.jpg
    ├── lbp.jpg
    ├── profile_faces.jpg
    ├── eye_detection.jpg
    ├── smile_detection.jpg
    ├── dnn.jpg
    ├── yunet.jpg
    └── yolov8.jpg
```

## 🔧 Usage

### Basic Usage

```python
python main.py
```

### Custom Image

Edit `main.py` and change the image path:

```python
image_path = os.path.join(script_dir, "input", "your_image.jpg")
```

### Adjust Detection Parameters

Modify detection thresholds in individual methods:

```python
# In haar_method()
faces = face_cascade.detectMultiScale(gray, 1.05, 3)
# Parameters: scaleFactor=1.05, minNeighbors=3
```

## 📈 Key Findings

### Best Overall: **YuNet** ⭐
- **Fastest**: 32.5ms per image
- **Most Accurate**: 26.67% accuracy on test image
- **Best Choice For**: Real-time applications, embedded systems

### Best Balance: **DNN**
- Moderate speed: 177ms
- Good accuracy: 13.33%
- **Best Choice For**: Balanced performance/accuracy tradeoff

### Best for Groups: **YOLOv8**
- Detects 3 faces (second-best detection rate)
- Slower but more thorough: 5.1 seconds
- **Best Choice For**: Object detection tasks, detailed analysis

### Classic Approach: **Haar Cascades**
- Very fast: 140ms
- Low accuracy: 6.67%
- **Best Choice For**: Legacy systems, offline processing

## 💻 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| opencv-python | 4.6+ | Image processing & cascade classifiers |
| numpy | 1.23+ | Numerical operations |
| ultralytics | 8.0+ | YOLOv8 detection |
| torch | 1.8+ | Deep learning backend (YOLOv8) |
| torchvision | 0.9+ | Vision utilities (YOLOv8) |

## 🎨 Output

The script generates annotated output images showing detected faces with:
- Bounding boxes around detected faces
- Color-coded by detection method
- Detection count and accuracy metrics

**Output Colors:**
- Green: Haar Cascade (default)
- Magenta: DNN
- Cyan: YuNet
- Yellow: Haar Alt3
- Orange: Profile faces
- Orange: Eyes detection
- Green: Smile detection
- Blue: YOLOv8

## 📊 Performance Metrics

Each method reports:
- **Faces**: Number of faces detected
- **Time**: Execution time in seconds
- **Accuracy**: Percentage compared to expected face count (15 in demo)

## 🔍 Model Details

### Haar Cascades
- **Type**: Classifier cascade
- **Training**: AdaBoost
- **Speed**: Very Fast
- **Accuracy**: Low-Medium

### DNN (Deep Neural Network)
- **Type**: SSD (Single Shot Detector)
- **Framework**: Caffe
- **Speed**: Fast
- **Accuracy**: Medium

### YuNet
- **Type**: Face Detection Network
- **Framework**: OpenCV
- **Speed**: Very Fast ⭐
- **Accuracy**: Medium-High ⭐

### YOLOv8
- **Type**: Object Detection (Person class)
- **Framework**: PyTorch
- **Speed**: Slow (first run), Medium (cached)
- **Accuracy**: Medium-High

## ⚠️ Limitations

- Eye and Smile detection require faces to be clearly visible
- Profile detection works best for 0-45 degree angles
- YOLOv8 initial run includes model download (~6.2MB)
- DNN model requires both `.prototxt` and `.caffemodel` files
- YuNet model requires `.onnx` file

## 🚦 Tips for Best Results

1. **Preprocessing**: Image is automatically upscaled 1.5x and CLAHE-enhanced
2. **Lighting**: Works best with good lighting conditions
3. **Face Size**: Minimum ~50x50 pixels for reliable detection
4. **Image Quality**: Higher resolution = better detection
5. **Angle**: Frontal faces work best; profile detection for side views

## 📝 License

MIT License - Feel free to use this for your projects!

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Add more detection methods
- Optimize existing implementations
- Improve accuracy metrics
- Add GPU support
- Create visualizations

## 📞 Support

For issues or questions:
1. Check the output folder for generated images
2. Verify all model files are present
3. Ensure dependencies are properly installed
4. Check Python version compatibility (3.7+)

## 🔗 References

- [OpenCV Cascade Classifiers](https://docs.opencv.org/master/db/d28/tutorial_cascade_classifier.html)
- [OpenCV DNN](https://docs.opencv.org/master/d2/d58/tutorial_table_of_content_dnn.html)
- [OpenCV YuNet](https://docs.opencv.org/master/c1/cbe/classcv_1_1FaceDetectorYN.html)
- [YOLOv8 Documentation](https://docs.ultralytics.com/)
- [Ultralytics GitHub](https://github.com/ultralytics/ultralytics)

## 🎓 Learning Resources

- Face Detection Basics: See `main.py` comments
- Model Comparison Logic: Study individual detection methods
- Performance Optimization: Examine preprocessing steps
- Real-time Implementation: Base on YuNet or Haar Cascade

---

**Made with ❤️ for Face Detection Enthusiasts**

Last Updated: 2026

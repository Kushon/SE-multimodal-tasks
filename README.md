# SE-multimodal-tasks

**SE-multimodal-tasks** is a machine learning project containing solutions to four tasks. It demonstrates image classification, text toxicity detection, audio transcription evaluation, and object detection on video. 
**Requires Python 3.12.**

## Project Tasks

### Task 1: Text Toxicity Detection
TinyTransformer model for binary classification of toxic comments from Jigsaw dataset. Computes accuracy, precision, recall, F1-score, and confusion matrix on 1000 test samples.

### Task 2: Audio Transcription (Whisper)
Evaluates OpenAI Whisper Tiny model on LibriSpeech dataset using Word Error Rate (WER). Processes 50 validation samples with text normalization for strict comparison.

### Task 3: MNIST Classification
SimpleNN neural network trained on MNIST dataset for handwritten digit recognition. Achieves ~97.78% test accuracy after 55 epochs with SGD optimizer. Full pipeline in `MNIST.ipynb` including data loading, training loop, and visualization.


### Task 4: YOLO Object Detection
Real-time inference with YOLOv11n/YOLOv8 on video files. Outputs annotated video with bounding boxes, FPS tracking, and confidence filtering. Processes `inputvideo.mp4` to `outputvideo.mp4`.


## Installation

```bash
git clone <repo-url>
```

## Usage

```bash
# Task 1: Text toxicity evaluation
cd task1
uv run --group task1 eval.py

# Task 2: Whisper WER evaluation  
cd task2
uv run --group task2 eval.py

# Task 3: MNIST training
uv run --group task3
# Then run task3/MNIST.ipynb

# Task 4: YOLO video detection (place inputvideo.mp4)
cd task4
uv run --group task4 eval.py

```

Models auto-download on first run. Use GPU for faster inference where supported.

## Project Structure

```
.
├── pyproject.toml     # Dependencies & config 
├── uv.lock           # Lockfile
├── MNIST.g       # Task 3: MNIST pipeline [attached_file:2]
├── eval.py (x3)      # Task-specific evaluation scripts
└── README.md
```
import torch
import evaluate
import re
from datasets import load_dataset, Audio
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from tqdm import tqdm

# ---------------- Configuration ----------------
MODEL_ID = "openai/whisper-tiny.en" # Using English-only tiny model for speed
DATASET_ID = "librispeech_asr"
DATASET_CONFIG = "clean"
DATASET_SPLIT = "validation"
NUM_SAMPLES = 50  # Number of samples to evaluate (set to None for full dataset)
BATCH_SIZE = 1    # Increase if you have a larger GPU

# ---------------- Setup ----------------
device = "cuda" if torch.cuda.is_available() else "mps" if torch.mps.is_available() else 'cpu'
print(f"Running on: {device}")

# Load Metric (Word Error Rate)
wer_metric = evaluate.load("wer")

# Load Model & Processor
print(f"Loading model: {MODEL_ID}...")
processor = WhisperProcessor.from_pretrained(MODEL_ID)
model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID).to(device)
model.config.forced_decoder_ids = None # Allow model to detect language/task automatically

# ---------------- Data Loading ----------------
print(f"Loading dataset: {DATASET_ID} ({DATASET_CONFIG})...")
# Streaming=True allows loading without downloading the entire TB-sized dataset
dataset = load_dataset(DATASET_ID, DATASET_CONFIG, split=DATASET_SPLIT, streaming=True)
dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))

if NUM_SAMPLES:
    dataset = dataset.take(NUM_SAMPLES)

# ---------------- Helper Functions ----------------
def normalize_text(text):
    """
    Normalizes text for strict WER comparison.
    Removes punctuation and converts to lowercase.
    """
    text = text.lower()
    # Remove punctuation characters (keep only letters, numbers, and spaces)
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text.strip()

# ---------------- Evaluation Loop ----------------
predictions = []
references = []

print("Starting evaluation...")
for sample in tqdm(dataset, total=NUM_SAMPLES):
    # 1. Preprocess Audio
    audio = sample["audio"]
    input_features = processor(
        audio["array"], 
        sampling_rate=audio["sampling_rate"], 
        return_tensors="pt"
    ).input_features.to(device)

    # 2. Generate Transcription
    with torch.no_grad():
        generated_ids = model.generate(input_features)
    
    # 3. Decode Token IDs to Text
    transcription = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

    # 4. Normalize and Store
    # LibriSpeech references are typically uppercase without punctuation.
    ref_norm = normalize_text(sample["text"])
    pred_norm = normalize_text(transcription)

    references.append(ref_norm)
    predictions.append(pred_norm)

# ---------------- Results ----------------
wer = wer_metric.compute(predictions=predictions, references=references)
print(f"\nResults over {len(predictions)} samples:")
print(f"Word Error Rate (WER): {wer:.4f} ({wer*100:.2f}%)")

# Print examples
print("\n--- Example Predictions ---")
for i in range(min(3, len(predictions))):
    print(f"Ref:  {references[i]}")
    print(f"Pred: {predictions[i]}")
    print("-" * 30)

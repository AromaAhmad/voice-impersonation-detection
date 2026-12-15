
# AI Voice Impersonation Detection System

An AI-based audio classification system that detects whether a voice recording is **Real (Bonafide)** or **Fake (Spoof)** using machine learning and acoustic feature analysis.

The system uses the ASVspoof 2019 Logical Access dataset, extracts 92 audio features, and applies a Support Vector Machine (SVM) classifier to identify potentially AI-generated or voice-converted speech.

## Project Overview

Voice cloning and AI-generated speech have made voice impersonation easier. This project aims to identify suspicious synthetic voices by analyzing acoustic characteristics of uploaded audio recordings.

The system provides:
- Real or Fake voice classification.
- Prediction confidence score.
- Audio waveform visualization.
- Mel spectrogram visualization.
- Feature-based explanation of predictions.

## Key Features

- Audio preprocessing at 16 kHz.
- Extraction of 92 acoustic features.
- MFCC and Delta-MFCC feature analysis.
- SVM classification with RBF kernel.
- Random Forest baseline comparison.
- Real/Fake prediction with confidence score.
- Waveform and Mel spectrogram visualization.
- Feature-based reason report.
- Streamlit web interface.

## Technologies Used

- Python
- Scikit-learn
- Librosa
- NumPy
- Pandas
- Matplotlib
- Streamlit
- Joblib

## Dataset

**ASVspoof 2019 Logical Access (LA)**

The dataset contains:
- Bonafide audio (genuine human speech).
- Spoof audio (synthetic and voice-converted speech).

The training and development sets contain attacks A01–A06, while the evaluation set includes unseen attacks A07–A19.

## System Architecture

The system follows this workflow:

1. Upload an audio recording.
2. Preprocess and resample audio to 16 kHz.
3. Extract 92 acoustic features.
4. Pass extracted features to the trained SVM classifier.
5. Predict whether the audio is Real or Fake.
6. Display prediction confidence and feature-based explanations.

## Model Performance

The final SVM model was evaluated on the ASVspoof 2019 LA dataset.

| Metric | Development | Evaluation |
|---|---:|---:|
| Accuracy | 92.1% | 86.8% |
| Precision | 87.2% | 94.7% |
| Recall | 98.6% | 84.7% |
| F1 Score | 92.6% | 89.4% |
| EER | 4.6% | 13.6% |

The evaluation set contains attacks that were not included in training and development.

## Project Structure

```text
voice-impersonation-detection/
│
├── app/
│   └── app.py
│
├── results/
│   └── svm_model.joblib
│
├── src/
│   ├── check_splits.py
│   ├── compare.py
│   ├── extract_features.py
│   ├── load_protocols.py
│   ├── make_demo_samples.py
│   ├── make_fake.py
│   ├── make_subset.py
│   ├── per_attack.py
│   ├── plot_one.py
│   ├── record_test.py
│   ├── save_model.py
│   └── train_baseline.py
│
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/AromaAhmad/voice-impersonation-detection.git
```

Navigate to the project directory:

```bash
cd voice-impersonation-detection
```

Install dependencies:

```bash
pip install streamlit numpy pandas librosa matplotlib scikit-learn joblib soundfile
```

**Dataset and model requirements:**

The ASVspoof dataset and generated feature files are not included in the repository listing. Obtain and prepare the dataset and feature files before running the application.

The application requires:

- `data/features/train.csv`
- `results/svm_model.joblib`
- Source code inside `src/`

## Run the Application

From the repository root directory, run:

```bash
streamlit run app/app.py
```

Upload a WAV, FLAC, MP3, or OGG recording and click **Analyze** to view the prediction.

## Results and Evaluation

The SVM achieved an Equal Error Rate (EER) of 13.6% on the evaluation subset.

The system performs better on known attacks than on unseen attacks. A17, A18, and A19 were particularly challenging.

## Limitations

- Evaluated using the ASVspoof 2019 LA dataset.
- Real-world telephone and noisy recordings have not been fully tested.
- Unseen synthetic voice attacks can be difficult to detect.
- Prediction confidence is not a guarantee of correctness.
- The system is a research prototype, not a forensic proof.

## Future Improvements

- Add LFCC acoustic features.
- Explore CNN-based spectrogram classification.
- Evaluate using the full dataset and multiple random seeds.
- Test on noisy and telephone-quality recordings.
- Add real-time microphone analysis.

## Team Members

| Name | Registration Number |
|---|---|
| Aroma Ahmad | BSCS51F24S003 |
| Fatima Basharat | BSCS51F24S015 |

**Department:** BS Computer Science  
**University:** University of Sargodha

## Conclusion

This project demonstrates how classical machine learning and acoustic feature extraction can help identify AI-generated and voice-converted speech.

The system combines audio analysis, SVM classification, performance evaluation, and an interactive Streamlit application to provide an explainable voice impersonation detection prototype.

---

**GitHub Repository:**  
https://github.com/AromaAhmad/voice-impersonation-detection

# BCI EEG Signal Processing and Motor Imagery Classification

## 1. Project Overview

This project demonstrates the foundations of Brain-Computer Interfaces (BCIs) through EEG signal processing, visualisation, feature extraction, and basic machine-learning classification.

It uses a public EEG dataset and open-source Python libraries to investigate left- and right-fist motor imagery. It was created for ANPP-OP Topic 8, Brain-Computer Interfaces: Foundations (EduQual Level 3, Diploma in Cloud Cyber Security).

A BCI has three main components: signal acquisition (recording EEG), signal processing (filtering, feature extraction, classification), and output (a command or decision).

## 2. Dataset

**Source:** PhysioNet EEG Motor Movement/Imagery Dataset
https://physionet.org/content/eegmmidb/1.0.0/

Credit: Schalk et al. (2004), BCI2000; Goldberger et al. (2000), PhysioNet.

- Subject: S006
- Main recording: S006R04.edf (left/right fist imagery)
- Prototype recording: S006R01.edf (used only by scripts in src/prototypes)
- Channels: 64
- Sampling frequency: 160 Hz
- Duration: approximately 123 seconds
- Format: EDF

The data is public and anonymised. The files are not stored in this repository (they are excluded by .gitignore). Download them with the commands in the setup section.

## 3. Tools and Libraries

- CentOS Stream 10
- Python 3.12
- MNE-Python
- NumPy
- SciPy
- Matplotlib
- Pandas
- Scikit-learn
- Git and GitHub

## 4. Setup

```
git clone https://github.com/abdullah08saleem/bci-eeg-project.git
cd bci-eeg-project
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
wget https://physionet.org/files/eegmmidb/1.0.0/S006/S006R04.edf
wget https://physionet.org/files/eegmmidb/1.0.0/S006/S006R01.edf
```

Run all commands from the project root.

## 5. Run the Project

```
python src/motor_imagery/visualization.py
python src/motor_imagery/frequency.py
python src/motor_imagery/classifier.py
```

Results are saved in the outputs/ folder.

## 6. Processing Pipeline

1. Load the EEG recording using MNE.
2. Read event annotations: T0 = rest, T1 = left-fist imagery, T2 = right-fist imagery.
3. Select the motor cortex channels C3, Cz and C4.
4. Apply a 1-40 Hz band-pass filter.
5. Visualise raw and filtered signals.
6. Calculate mu (8-13 Hz) and beta (13-30 Hz) band power for each event type.
7. Extract features from the motor imagery trials.
8. Train a Logistic Regression classifier.
9. Evaluate it with Leave-One-Out cross-validation.

## 7. Visualisation Approach

Matplotlib is used to plot the raw EEG, the filtered EEG, the frequency spectrum, and mu/beta band power for rest, left imagery and right imagery. Raw and filtered signals are compared side by side so the effect of filtering is visible. A confusion matrix shows the classifier results. All figures are saved as PNG files in outputs/, so results can be checked without re-running the code.

## 8. Signal-Processing Technique: Band-Pass Filtering

A band-pass filter keeps one range of frequencies and removes the rest. A 1-40 Hz filter removes slow drift below 1 Hz (from sweat and movement) and high-frequency noise above 40 Hz, while keeping the mu (8-13 Hz) and beta (13-30 Hz) rhythms linked to motor activity. Analogy: it works like a radio tuner that keeps one range of stations and drops the static.

## 9. Interpretation of Results

Mean band power (uV^2) from outputs/motor_imagery_band_power.csv:

| Channel | Band | Rest | Left imagery | Right imagery |
|---|---|---|---|---|
| C3 | Mu | 17.07 | 13.10 | 13.77 |
| C3 | Beta | 56.10 | 38.89 | 38.50 |
| Cz | Mu | 14.23 | 13.89 | 12.24 |
| Cz | Beta | 46.44 | 31.58 | 25.94 |
| C4 | Mu | 12.26 | 11.67 | 11.05 |
| C4 | Beta | 43.64 | 33.41 | 27.75 |

- Power is lower during imagery than at rest in every channel and band, and the drop is largest in beta. This matches event-related desynchronisation (ERD): motor-related rhythms weaken when a person imagines movement.
- The expected left/right pattern is not clearly visible. Left imagery should reduce power at C4 and right imagery at C3, but the differences here are small and partly in the opposite direction.
- The classifier reached 53.33% accuracy on 15 trials, close to chance (50%).

Conclusion: this is one short recording from one subject, so the project demonstrates the BCI pipeline and does not show a reliable BCI. A real system would use many trials, several subjects, and stronger methods such as CSP.

## 10. Project Outputs

The outputs/ folder contains:

- Raw and filtered EEG visualisations and the frequency spectrum (from the earlier prototype scripts)
- Motor imagery filtering comparison and band-power plots and CSV
- Classification confusion matrix, predictions CSV and performance report

## 11. Project Structure

```
bci-eeg-project/
|-- README.md
|-- requirements.txt
|-- outputs/                 results and figures
`-- src/
    |-- motor_imagery/       main scripts (visualization, frequency, classifier)
    `-- prototypes/          earlier exploratory scripts (need S006R01.edf)
```

## 12. Ethics and Privacy of Neural Data

Neural data can reveal health conditions, emotional state, attention and possibly identity, and it cannot be changed if it leaks. This project uses only anonymised, public data. Real BCI systems need informed consent, data minimisation, encryption in storage and transit, strict access control, and protection against misuse by employers or insurers.

## 13. Limitations and Future Improvements

- Increase the number of recordings and trials.
- Test on additional subjects and use subject-independent evaluation.
- Explore other features and algorithms, such as CSP.

## 14. Author

Abdullah Saleem, Diploma in Cloud Cyber Security (EduQual Level 3), ANPP-OP Topic 8.

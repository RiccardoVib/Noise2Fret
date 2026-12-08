# Noise2Fret

This code repository is for the article _Noise2Fret: Event-Based Audio-To-Tab Guitar Transcription_ (on review)

This repository contains all the necessary utilities to use our architecture. Find the code located inside the "./src" folder.

<p align="center">
<img src="../model.png" width="800"/>
 <br/>
  <em>Figure 1: Overview of the proposed Noise2Fret architecture at inference time. Two auxiliary heads process the waveform and spectral features: an event-count head, whose learned attention pooling is concatenated with mean pooling before the classifier, and an onset head with a dilated convolution, FiLM-conditioned on the count head’s soft distribution.
Their outputs n and p(j) are combined into an additive bias on the cross-attention logits, applied in four U-Net blocks (shaded). Spectral features, the diffusion timestep, and padding mask are injected at every block.</em>
   </p>

| Model               | # Params | FLOPs |
|---------------------|---------|-------|
| Noise2Fret          | 26 M | 643 M |
| TabCNN+Conformer [1] | 8.4 M | 1.8 M |
| FretNet [2]         | 8.4 M | 403 M |

**Table:** Computational complexity of the models considered in this study, reported as number of trainable parameters and floating-point operations per second (FLOPs).

[1] K. Sehun, H. Tomoki, and T. Tomoki, “Note-level automatic guitar transcription using attention mechanism,” in EUSIPCO, 2022, pp. 229–233.

[2] F. Cwitkowitz, T. Hirvonen, and A. Klapuri, “Fret-net: Continuous-valued pitch contour streaming for polyphonic guitar tablature transcription,” in Proceedings of IEEE International Conference on Acoustics, Speech, and Signal Processing (ICASSP), 2023.


| Model | GOAT PP | GOAT PR | GOAT PF | GOAT TP | GOAT TR | GOAT TF | GOAT TDR | GuitarSet PP | GuitarSet PR | GuitarSet PF | GuitarSet TP | GuitarSet TR | GuitarSet TF | GuitarSet TDR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FN | 0.54 | 0.65 | 0.59 | 0.50 | 0.61 | 0.55 | 0.93 | 0.54 | **0.74** | 0.63 | 0.77 | 0.66 | 0.56 | 0.89 |
| TC | 0.80 | 0.68 | 0.74 | 0.77 | 0.66 | 0.71 | 0.96 | **0.81** | 0.66 | 0.73 | 0.78 | 0.63 | 0.70 | 0.95 |
| N2F | **0.87** | **0.79** | **0.82** | **0.87** | **0.79** | **0.82** | **0.99** | 0.79 | 0.72 | **0.76** | **0.79** | **0.72** | **0.76** | **0.99** |
| N2F† | 0.85 | 0.78 | 0.81 | 0.85 | 0.78 | 0.81 | 0.99 | 0.78 | 0.71 | 0.75 | 0.78 | 0.71 | 0.75 | 0.99 |
| N2F (Oracle-count) | 0.92 | 0.91 | 0.91 | 0.89 | 0.88 | 0.89 | 0.97 | 0.81 | 0.80 | 0.80 | 0.74 | 0.74 | 0.74 | 0.92 |
| N2F (Oracle-onsets) | 0.92 | 0.91 | 0.91 | 0.89 | 0.88 | 0.89 | 0.97 | 0.82 | 0.80 | 0.81 | 0.76 | 0.75 | 0.75 | 0.92 |
| N2F (100ms) | 0.76 | 0.72 | 0.74 | 0.75 | 0.72 | 0.74 | 0.99 | 0.85 | 0.85 | 0.85 | 0.84 | 0.84 | 0.84 | 0.98 |

**Table 1.** Note-level tablature metrics on GOAT and GuitarSet for FretNet (FN), TabCNN-Conformer (TC), Noise2Fret (N2F), and Noise2Fret without onset-conditioned cross-attention (N2F†). Best performances are highlighted in bold.
 
 ### Folder Structure

```
./
├── src
├── data_preprocess
└── weights
```

### Contents

1. [Datasets](#datasets)
2. [How to Preprocess dataset](#how-to-preprocess-dataset)
3. [How to Train and Run Inference](#how-to-train-and-run-inference)

<br/>

# Datasets

Datasets are here: 
- [GuitarSet](https://zenodo.org/records/3371780)
- [GOAT](https://zenodo.org/records/17706552)

# How To Preprocess Dataset (GOAT)

The script retrieves dataset information and automatically creates a new directory containing the following files for each item in the dataset:

- .npz file — stores audio data

- .csv file — stores metadata and tab information

The output directory is generated at runtime and organized per dataset entry.

```
cd ./src/data_preprocess
python BuildDataset.py
```

# How To Train and Run Inference 

First, install Python dependencies:
```
cd ./
pip install -r requirements.txt
```

To train models, use the ```training.py``` script or via SSH with ```run.sh```.
Ensure you have loaded the dataset into the chosen datasets folder.

### Available Options

--data_dir - Root directory where the datasets are stored [str] (default="./data")

--model_path - Path to save or load the model checkpoint [str] (default="./models/model.pt")

--noise_steps - Number of diffusion noise steps [int] (default=20)

--base_channels - Hidden dimension size (base number of channels) of the network [int] (default=64)

--embed_dim - Embedding dimension size [int] (default=32)

--batch_size - Number of samples per batch [int] (default=128)

--epochs - Number of training epochs [int] (default=60)

--lr - Initial learning rate [float] (default=3e-4)
 
--train_model - When True, train the model before test [bool] (default=False)

Example training case: 
```
cd ./src
python training.py \
  --data_dir ./data \
  --model_path ./models/my_model \
  --noise_steps 20 \
  --base_channels 64 \
  --embed_dim 32 \
  --batch_size 128 \
  --epochs 60 \
  --lr 3e-4 \
  --train_model True
```

To only run inference on an existing pre-trained model, set the "train_model" flag to False. In this case, ensure you have the existing model and dataset (to use for inference) both in their respective directories with corresponding names.

Example inference case:
```
cd ./
python training.py \
  --data_dir ./data \
  --model_path ./models/my_model \
  --noise_steps 20 \
  --base_channels 64 \
  --embed_dim 32 \
  --batch_size 128 \
  --epochs 60 \
  --lr 3e-4 \
  --train_model False
```

### Training on Guitarset 

To train models on Guitarset, use the ```training_guitarSet.py``` script 

```
cd ./src
python training_guitarSet.py \
  --data_dir ./data \
  --model_path ./models/my_model \
  --noise_steps 20 \
  --base_channels 64 \
  --embed_dim 32 \
  --batch_size 128 \
  --epochs 60 \
  --lr 3e-4 \
  --train_model True
```

### Baseline Options

To train baseline models on GOAT, use the ```baselines_training.py``` script and choose between "TabCNN" and "FRET" as the baseline argument.

```
cd ./src
python baselines_training.py \
  --data_dir ./data \
  --model_path ./models/my_model \
  --batch_size 128 \
  --epochs 60 \
  --lr 3e-4 \
  --baseline="TabCNN" \
  --train_model True
```


           
# Bibtex

If you use the code included in this repository or any part of it, please acknowledge its authors by adding a reference to these publications:

```

```

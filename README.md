# RF-DETR Object Detection — Operating Room Equipment

A real-time DETR-based object detection model fine-tuned to detect operating room equipment: C-ARM, Chairs, Medical Display, Monitor, and O-ARM. RF-DETR combines the transformer set-prediction approach of DETR with receptive-field optimizations for faster training and inference compared to traditional DETR variants.

## Project Structure

```
RF-DETR/
├── myenv/                    # Python virtual environment (not tracked)
├── dataset/
│   ├── train/                  # Training images + COCO annotations
│   ├── valid/                  # Validation images + COCO annotations
│   └── test/                   # Test images + COCO annotations
├── output/                   # Checkpoints, logs, eval results (generated)
├── rf_detr.py                 # Training script
└── README.roboflow.txt        # Dataset metadata from Roboflow
```

## Sample Results (Epoch 35/100)

| Class | AP 50:95 | AR | F1 | Precision | Recall |
|---|---|---|---|---|---|
| C-ARM | 0.5996 | 0.8476 | 0.7895 | 0.8824 | 0.7143 |
| Chairs | 0.7798 | 0.9455 | 0.8182 | 0.8182 | 0.8182 |
| Medical_Display | 0.6880 | 0.7800 | 0.8947 | 0.9444 | 0.8500 |
| Monitor | 0.5007 | 0.7712 | 0.6541 | 0.6047 | 0.7123 |
| O-ARM | 0.4331 | 0.7000 | 0.6486 | 0.8571 | 0.5217 |

Overall: AP50:95 0.6002, AP50 0.7555, AP75 0.6296, F1 0.7610, Precision 0.8214, Recall 0.7233

## Requirements

- A Linux machine (WSL Ubuntu works fine)
- Python 3.12
- ~1–2 GB free disk space for the dataset and weights
- GPU recommended for training (CPU training will be significantly slower)

## Setup on a New Machine

### 1. Check Python and create a virtual environment

```bash
python3 --version
sudo apt update
sudo apt install python3.12-venv
python3 -m venv myenv
source myenv/bin/activate
```

### 2. Install dependencies

```bash
pip install rfdetr tensorboard
```

### 3. Download the dataset

This pulls the COCO-format dataset (train/valid/test splits + annotations) from Roboflow and unpacks it into the project folder:

```bash
curl -L "https://app.roboflow.com/ds/ZMbOkz5NlL?key=w7JGQP762M" > roboflow.zip; unzip roboflow.zip; rm roboflow.zip
```

> Run this from inside the `dataset/` folder so the resulting `train/`, `valid/`, and `test/` folders are picked up correctly.

### 4. Update the dataset path

`rf_detr.py` uses a hardcoded `dataset_dir` in `model.train(...)`. Open the file and update it to point to **your** dataset location:

```python
model.train(
    dataset_dir="/home/<your-username>/RF-DETR/dataset",
    output_dir="output",
    epochs=100,
    ...
)
```

## Training

With the virtual environment activated:

```bash
python3 rf_detr.py
```

The script trains for 100 epochs, logging per-class metrics and progress to the terminal as well as TensorBoard. Checkpoints are saved to `output/`, with the best-performing model saved as:

```
output/checkpoint_best_total.pth
```

### Monitoring training with TensorBoard

```bash
tensorboard --logdir output
```

## Notes

- `eval_interval=1` runs validation every epoch, so per-class metrics (AP, AR, F1, Precision, Recall) are printed after each epoch — useful for tracking which classes need more data.
- O-ARM and Monitor currently have the weakest AP 50:95 scores; consider adding more training samples or augmentations for these classes.
- Re-running `rf_detr.py` will overwrite checkpoints in `output/` unless the output directory is changed between runs.

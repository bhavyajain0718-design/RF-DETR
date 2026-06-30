from rfdetr import RFDETRNano
import torch

# Check device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Initialize Nano model
model = RFDETRNano(device=device)

model.train(
    # ── Core Parameters ──────────────────────────
    dataset_dir="/home/bhavya_jain/RF-DETR/dataset",
    output_dir="output",
    epochs=100,
    batch_size=4,              # Nano is lighter, can handle more
    grad_accum_steps=4,        # effective batch = 4×4 = 16 ✅

    # ── Learning Rate ────────────────────────────
    lr=1e-4,
    lr_encoder=1.5e-4,
    warmup_epochs=5, #For the first 5 epochs, learning rate starts very small and gradually increases, Prevents the model from making wild updates at the beginning

    # ── Resolution ───────────────────────────────
    resolution=640,            # divisible by 32 ✅

    # ── Regularization ───────────────────────────
    weight_decay=1e-4,

    # ── Memory Optimization ───────────────────────
    gradient_checkpointing=True,  # saves GPU memory

    # ── Early Stopping ───────────────────────────
    early_stopping=True,
    early_stopping_patience=15,
    early_stopping_min_delta=0.005,

    # ── Checkpoints ──────────────────────────────
    checkpoint_interval=10,

    # ── Logging ──────────────────────────────────
    tensorboard=True,
    progress_bar=True,

    # ── Evaluation ───────────────────────────────
    eval_interval=1,
    log_per_class_metrics=True,
)

print("✅ Training complete!")
print("Best model: output/checkpoint_best_total.pth")
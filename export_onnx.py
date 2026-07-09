from rfdetr import RFDETRNano

model = RFDETRNano(pretrain_weights="C:/Users/Bhavya Jain/OneDrive/Desktop/detr_windows/checkpoint_best_total.pth")
model.export()

# Export to ONNX
model.export(
    format="onnx",
    output_path="best.onnx"
)
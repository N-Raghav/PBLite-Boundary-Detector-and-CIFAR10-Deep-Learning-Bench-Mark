import torch
import torch.onnx
# Import your architectures from your existing Network file
from Network import CIFAR10Model, VGGNet, ResNet, ResNeXt, DenseNet

def export_to_onnx(model_class, model_name, **kwargs):
    """
    Instantiates a model and exports it to ONNX format for Netron visualization.
    """
    print(f"Exporting {model_name}...")
    
    # 1. Instantiate the model
    # We use standard CIFAR-10 parameters (32x32 input)
    model = model_class(InputSize=3*32*32, OutputSize=10, **kwargs)
    model.eval() # Set to evaluation mode

    # 2. Create dummy input (Batch Size 1, 3 Channels, 32x32 Height/Width)
    # This is required for ONNX to trace the data flow
    dummy_input = torch.randn(1, 3, 32, 32)

    # 3. Export
    output_file = f"{model_name}.onnx"
    torch.onnx.export(
        model, 
        dummy_input, 
        output_file, 
        export_params=True,        # Store the trained parameter weights inside the model file
        opset_version=11,          # Standard ONNX version
        do_constant_folding=True,  # Optimization
        input_names=['input'],     # Name input node
        output_names=['output']    # Name output node
    )
    print(f"Successfully saved {output_file}")

if __name__ == "__main__":
    # --- Export LeNet ---
    export_to_onnx(CIFAR10Model, "LeNet")

    # --- Export VGGNet ---
    export_to_onnx(VGGNet, "VGGNet")

    # --- Export ResNet ---
    # Default is [2, 2, 2, 2] blocks
    export_to_onnx(ResNet, "ResNet")

    # --- Export ResNeXt ---
    # Default is C=4
    export_to_onnx(ResNeXt, "ResNeXt")

    # --- Export DenseNet ---
    # Default growth_rate=12
    export_to_onnx(DenseNet, "DenseNet")

    print("\nDone! Download the .onnx files and open them at https://netron.app")
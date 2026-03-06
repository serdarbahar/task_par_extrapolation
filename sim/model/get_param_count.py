# get parameter count of a loaded model
import torch
import torch.nn as nn
from . import model_perfect_paired as model_module

def get_parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":
    # Example dimensions (these should match the actual model's expected dimensions)
    d_x = 10    # Dimension of x
    d_y1 = 5    # Dimension of y1
    d_y2 = 5    # Dimension of y2
    d_param = 8 # Dimension of parameters

    # Instantiate the model
    model = model_module.DualEncoderDecoder(d_x, d_y1, d_y2, d_param)

    # Get the parameter count
    param_count = get_parameter_count(model)
    print(f"Total trainable parameters in the model: {param_count}")
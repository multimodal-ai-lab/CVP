"""The initial DEVICE of the spec model modules (each imports its own copy; the adapter sets it on the module)."""
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

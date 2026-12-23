import os

import folder_paths


def state_path(filename):
    directory = os.path.join(folder_paths.models_dir, "model_states")
    if not filename.endswith(".safetensors"):
        filename += ".safetensors"
    path = os.path.abspath(os.path.join(directory, filename))
    if not folder_paths.is_within_directory(directory, path):
        raise ValueError(f"Model state files must be inside models/model_states: {filename!r}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path

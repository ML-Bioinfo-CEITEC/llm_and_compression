import zipfile
from pathlib import Path

import gdown

output_directory = Path("src/gpt2/DNA_data/dnabert_data/")
filename = "dnabert_2_pretrain.zip"

if not (output_directory / filename).exists():
    gdown.download(id="1dSXJfwGpDSJ59ry9KAp8SugQLK35V83f", output=output_directory)


with zipfile.ZipFile(output_directory / filename, "r") as zip_ref:
    zip_ref.extractall(output_directory)

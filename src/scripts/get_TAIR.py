import gzip
import shutil
from pathlib import Path

import fire
import requests

root_url = "https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-60/fasta/arabidopsis_thaliana/dna/"
n_chromosomes = 5


def get_TAIR(dir_to_save: str) -> None:
    dir_to_save: Path = Path(dir_to_save)

    (dir_to_save / "compressed").mkdir(exist_ok=True)
    (dir_to_save / "raw").mkdir(exist_ok=True)

    for i in range(1, n_chromosomes + 1):
        filename = f"Arabidopsis_thaliana.TAIR10.dna.chromosome.{i}.fa.gz"
        with open(dir_to_save / "compressed" / filename, "wb") as out_file:
            content = requests.get(root_url + filename, stream=True).content
            out_file.write(content)

        with gzip.open(dir_to_save / "compressed" / filename, "rb") as f_in:
            with open(dir_to_save / "raw" / filename.replace(".gz", ""), "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)


if __name__ == "__main__":
    fire.Fire(get_TAIR)

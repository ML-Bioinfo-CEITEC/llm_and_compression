import hashlib
import os
import re
import shutil
import stat
import subprocess
import zipfile
from pathlib import Path

import wget

output_directory = "DNA_data"


def get_genome():
    url = "https://ftp.ncbi.nlm.nih.gov/pub/datasets/command-line/LATEST/linux-amd64/datasets"

    print("1) Downloading NCBI datasets")
    ncbi_datasets_executable_path = "ncbi_datasets"
    wget.download(url, out=ncbi_datasets_executable_path)

    # make the ncbi_datasets executable
    st = os.stat(ncbi_datasets_executable_path)
    os.chmod(ncbi_datasets_executable_path, st.st_mode | stat.S_IEXEC)

    if not os.path.isdir(output_directory):
        os.makedirs(output_directory)

    genome_zip_path = os.path.join(output_directory, "human_genome_dataset.zip")

    print("2) Downloading GRCh38.p14 genome")
    run_result = subprocess.run(
        [
            "./ncbi_datasets",
            "download",
            "genome",
            "accession",
            "GCF_000001405.40",
            "--filename",
            genome_zip_path,
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    print("3) Extracting zip")
    with zipfile.ZipFile(genome_zip_path, "r") as zip_ref:
        zip_ref.extractall(output_directory)

    print("4) Checking md5 checksums")
    checksum = None
    target_file_path = os.path.join(
        "ncbi_dataset",
        "data",
        "GCF_000001405.40",
        "GCF_000001405.40_GRCh38.p14_genomic.fna",
    )
    with open(os.path.join(output_directory, "md5sum.txt"), "r") as f:
        for line in f.readlines():
            contents = line.split()
            if contents[1] == target_file_path:
                checksum = contents[0]

    unzipped_genome_path = os.path.join(output_directory, target_file_path)

    with open(unzipped_genome_path, "rb") as file_to_check:
        # read contents of the file
        data = file_to_check.read()
        # pipe contents of the file through
        md5_returned = hashlib.md5(data).hexdigest()

    if md5_returned != checksum:
        print("Checksums don't match, aborting!")
        os.remove(ncbi_datasets_executable_path)
        try:
            shutil.rmtree(output_directory)
        except OSError as e:
            print("Error: %s - %s." % (e.filename, e.strerror))
    else:
        print("checksums match, continue")

    Path(unzipped_genome_path).rename(
        os.path.join(output_directory, "GRCh38.p14.fna")
    )  # mv

    print("5) Done, cleaning up")
    if os.path.exists(os.path.join(output_directory, "GRCh38.p14.fna")):
        os.remove(genome_zip_path)
        os.remove(ncbi_datasets_executable_path)
        if os.path.exists(os.path.join(output_directory, "README.md")):
            os.remove(os.path.join(output_directory, "README.md"))
            os.remove(os.path.join(output_directory, "md5sum.txt"))

        try:
            shutil.rmtree(os.path.join(output_directory, "ncbi_dataset"))
        except OSError as e:
            print("Error: %s - %s." % (e.filename, e.strerror))


def process_data(in_filename: str, out_filename: str, max_line_len: int = 1000):
    contents_buffer = ""
    with open(out_filename, "w") as out_file:
        with open(in_filename, "r") as genome_data_file:
            for line in genome_data_file:
                line = line.strip()
                if line.find(">") != 0:  # remove header lines
                    line = line.upper().replace(" ", "")
                    line = re.sub("[^ACTG]", "", line)
                    contents_buffer += line
                    if len(contents_buffer) > max_line_len:
                        contents_buffer = contents_buffer.strip()
                        out_file.write(contents_buffer + "\n")
                        contents_buffer = ""


def create_train_valid_split(
    input_filename: str, train_filename: str, valid_filename: str
):
    line_num = 0
    with (
        open(input_filename, "r") as data_file,
        open(train_filename, "w") as train_file,
        open(valid_filename, "w") as valid_file,
    ):
        for line in data_file:
            if line_num % 10 == 0:
                valid_file.write(line)
            else:
                train_file.write(line)
            line_num += 1


get_genome()

in_filename = os.path.join(output_directory, "GRCh38.p14.fna")
line_out_filename = os.path.join(output_directory, "GRCh38.p14.fna.line")
train_file_path = os.path.join(output_directory, "GRCh38.p14.fna.line.train")
valid_file_path = os.path.join(output_directory, "GRCh38.p14.fna.line.valid")

process_data(in_filename, line_out_filename)
create_train_valid_split(line_out_filename, train_file_path, valid_file_path)

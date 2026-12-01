"""Download and extract the NASA CMAPSS turbofan dataset."""

import os
import zipfile

import requests

# direct download link of the zipped CMAPSSData folder
URL_CMAPSS = "https://seafile.cloud.uni-hannover.de/f/da539b30c1ad4e758ee7/?dl=1"


def download_cmapss(path_output, url=URL_CMAPSS):
    """Download the CMAPSS archive and extract it into ``path_output``.

    Args:
        path_output: Directory the dataset files are extracted to.
        url: Direct download link of the zip archive.

    Raises:
        requests.HTTPError: If the download fails.
        zipfile.BadZipFile: If the downloaded file is not a zip archive.
    """
    path_zip = f"{path_output}.zip"

    # stream the archive to disk
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with open(path_zip, "wb") as file:
            for chunk in response.iter_content(chunk_size=8192):
                file.write(chunk)

    # extract, then remove the archive
    try:
        with zipfile.ZipFile(path_zip) as archive:
            archive.extractall(path_output)
    finally:
        os.remove(path_zip)
    print(f"CMAPSS data extracted to {path_output}")


if __name__ == "__main__":
    download_cmapss(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "CMAPSSData")
    )

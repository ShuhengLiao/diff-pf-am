"""Cache the exact torchvision VGG16 IMAGENET1K_V1 weights used by WD."""
import argparse
import shutil
from pathlib import Path
from urllib.request import urlopen

from diffpf.common.io import sha256, write_json

URL = "https://download.pytorch.org/models/vgg16-397923af.pth"
SHA256 = "397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0"
FILENAME = "vgg16-397923af.pth"


def verify_weights(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing VGG16 weights: {path}. Prepare them with "
            "python -m diffpf.common.prepare_weights --output-dir PATH")
    if sha256(path) != SHA256:
        raise ValueError(f"VGG16 IMAGENET1K_V1 checksum differs: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source", type=Path, help="Copy an existing verified cache file")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    destination = args.output_dir / FILENAME
    if not destination.exists():
        temporary = destination.with_suffix(".partial")
        if args.source:
            shutil.copyfile(verify_weights(args.source), temporary)
        else:
            with urlopen(URL, timeout=60) as response, temporary.open("wb") as stream:
                shutil.copyfileobj(response, stream)
        verify_weights(temporary)
        temporary.replace(destination)
    verify_weights(destination)
    write_json(args.output_dir / "manifest.json", dict(
        model="torchvision.models.VGG16_Weights.IMAGENET1K_V1", url=URL,
        filename=FILENAME, sha256=SHA256))
    print(destination.resolve())


if __name__ == "__main__":
    main()

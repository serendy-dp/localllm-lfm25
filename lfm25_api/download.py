from pathlib import Path

from huggingface_hub import hf_hub_download

from lfm25_api.config import settings

QUANTIZATION_FILES = {
    "Q4_0": "LFM2.5-1.2B-Instruct-Q4_0.gguf",
    "Q4_K_M": "LFM2.5-1.2B-Instruct-Q4_K_M.gguf",
    "Q5_K_M": "LFM2.5-1.2B-Instruct-Q5_K_M.gguf",
    "Q6_K": "LFM2.5-1.2B-Instruct-Q6_K.gguf",
    "Q8_0": "LFM2.5-1.2B-Instruct-Q8_0.gguf",
    "BF16": "LFM2.5-1.2B-Instruct-BF16.gguf",
    "F16": "LFM2.5-1.2B-Instruct-F16.gguf",
}


def download_model(
    quantization: str = settings.quantization,
    output_dir: Path = Path("models"),
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    filename = QUANTIZATION_FILES.get(quantization)
    if not filename:
        raise ValueError(
            f"Unknown quantization: {quantization}. Choose from: {list(QUANTIZATION_FILES.keys())}"
        )

    print(f"Downloading {filename} from {settings.model_repo}...")

    model_path = hf_hub_download(
        repo_id=settings.model_repo,
        filename=filename,
        local_dir=output_dir,
        local_dir_use_symlinks=False,
    )

    print(f"Model downloaded to: {model_path}")
    return Path(model_path)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Download LFM 2.5 model")
    parser.add_argument(
        "--quantization",
        "-q",
        default=settings.quantization,
        choices=list(QUANTIZATION_FILES.keys()),
        help="Quantization level (default: Q4_K_M)",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        default=Path("models"),
        help="Output directory (default: models)",
    )

    args = parser.parse_args()
    download_model(args.quantization, args.output_dir)


if __name__ == "__main__":
    main()

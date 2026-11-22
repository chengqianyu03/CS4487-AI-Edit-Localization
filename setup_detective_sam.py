import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".venv-detectivesam"
REPO = ROOT / "checkpoints" / "DetectiveSAM"
HF_REVISION = "a90e147e985ef8f532d3b38d9319e494275201a9"
SAM2_REVISION = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
BASE = "sam2configs/sam2.1_hiera_base_plus.pt"
BASE_SHA = "a2345aede8715ab1d5d31b4a509fb160c5a4af1970f199d9054ccfb746c004c5"
HEADS = {
    "detective_sam_sota": ("checkpoints/detective_sam_sota.pth", "0c7c33c4c4ddb82459bc2b6bbfdfd1003561e2714d02163b3daffb25ede4e1cf"),
    "detective_sam": ("checkpoints/model_epoch22_batch999_score1.1114.pth", "898e64f831f6e7e4e8486c0f27b139cbaa44119c449fad2570ab4f6b331ef421"),
}
WINNER = {
    "runs/adn_dinov2_s_s784_aug-light_r8_ema/best.pt": "2e7eb89d3eeb76d10a8eb0c3f3b260630711d2cc077a5f980c88342b3769e39b",
    "runs/small_boundary_trial_v1/head.pt": "52499386bfb8c4a0b3338319a04cb33440ccab94e9c57e175541c5cd81295cc2",
    "runs/detective_sam_cityu_decoder/best.pt": "63b206da7ca9800a3daa66591082735174b0f5e43e773b643819de45c0c72b8e",
    "runs/deadline_sam_native_v1/fusion.pt": "1225602c5f95173df3bba08f084900c4f6183ee11dcaf8ad4709fbd80d3346d4",
    "runs/native_contour_context_v1/context.pt": "ed7fd34ad9915adb8a3ce647c29c0c99624b656d4224230757a26907c53eb014",
    "runs/native_multiscale_expert_v1/experts.pt": "a26ca403f7e5d279f5339e0d245bd6f5ad1847eefa65a0b857fae4ac65ef6fcb",
}
DINO_FILE = "dinov2_vits14_pretrain.pth"
DINO_SHA = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
DINO_SOURCE_SHA = "2c20f583de9311c2e4f0aac31cdd0c60b0d78fb98615ca5e3871a9dcbb9a62e1"


def check_file(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch: {path}; expected {expected}, got {actual}")


def dino_source_matches(repo):
    if not (repo / "hubconf.py").is_file():
        return False
    tree = hashlib.sha256()
    files = [repo / "hubconf.py", *(repo / "dinov2").rglob("*.py")]
    for path in sorted(files, key=lambda file: file.relative_to(repo).as_posix()):
        content = path.read_bytes().replace(b"\r\n", b"\n")
        tree.update(path.relative_to(repo).as_posix().encode() + b"\0" + hashlib.sha256(content).digest())
    return tree.hexdigest() == DINO_SOURCE_SHA


def winner_assets(download):
    import torch
    from localization.models.adn import DINOV2_SMALL_REVISION, dinov2_repo

    for relative, expected in WINNER.items():
        check_file(ROOT / relative, expected)
    sam_files = (BASE, "sam2configs/sam2.1_hiera_b+.yaml", "detectivesam_inference/runtime.py",
                 "detectivesam_inference/dataset.py", "detectivesam_inference/models/forgerylocalizer.py")
    if not all((REPO / name).is_file() for name in sam_files):
        if not download:
            raise FileNotFoundError("Missing SAM2 architecture or base: run --prepare-winner while online")
        fetch_assets("base-only")
    check_file(REPO / BASE, BASE_SHA)
    if not dino_source_matches(dinov2_repo("dinov2_vits14")):
        if not download or os.environ.get("DINOV2_REPO"):
            raise ValueError("DINO source missing or different; use --prepare-winner without a conflicting DINOV2_REPO")
        torch.hub.load(f"facebookresearch/dinov2:{DINOV2_SMALL_REVISION}", "dinov2_vits14", pretrained=False,
                       trust_repo=True, skip_validation=True)
        if not dino_source_matches(dinov2_repo("dinov2_vits14")):
            raise ValueError("Pinned DINO source failed its SHA-256 check")
    weights = Path(torch.hub.get_dir()) / "checkpoints" / DINO_FILE
    if download and not weights.exists():
        weights.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(f"https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/{DINO_FILE}",
                                       str(weights), hash_prefix=DINO_SHA)
    check_file(weights, DINO_SHA)
    print("Verified six trained checkpoints, both generic backbones, and the winning DINO source.")


def install_packages(python):
    def pip(*arguments):
        subprocess.run([str(python), "-m", "pip", "install", *arguments], check=True,
                       env={**os.environ, "SAM2_BUILD_CUDA": "0", "PIP_REQUIRE_VIRTUALENV": "true"})

    pip("pip==24.3.1", "setuptools==75.8.2", "wheel==0.45.1")
    pip("numpy==1.26.4", "scipy==1.14.1", "Pillow==11.2.1", "opencv-python-headless==4.10.0.84", "hydra-core==1.3.2",
        "iopath==0.1.10", "tqdm==4.67.1", "huggingface_hub==0.34.4", "pytest==8.3.5")
    pip("torch==2.5.1+cu124", "torchvision==0.20.1+cu124", "--index-url", "https://download.pytorch.org/whl/cu124")
    pip("--no-build-isolation", f"SAM-2 @ https://codeload.github.com/facebookresearch/sam2/zip/{SAM2_REVISION}")
    subprocess.run([str(python), "-m", "pip", "check"], check=True)


def fetch_assets(checkpoint):
    from huggingface_hub import snapshot_download

    patterns = ["detectivesam_inference/*.py", "detectivesam_inference/models/*.py", "sam2configs/sam2.1_hiera_b+.yaml", BASE]
    weights = [(BASE, BASE_SHA)]
    if checkpoint != "base-only":
        head, head_sha = HEADS[checkpoint]
        demo = "demo/flux_test/*/548.png" if checkpoint == "detective_sam_sota" else "demo/cocoglide/*/banana_28809.png"
        patterns.extend([head[:-4] + "_params.yaml", head, "pytest.ini", "tests/test_regression.py", demo])
        weights.append((head, head_sha))
    snapshot_download(repo_id="Gertlek/DetectiveSAM", revision=HF_REVISION, local_dir=REPO, max_workers=1,
                      allow_patterns=patterns)
    for relative, expected in weights:
        check_file(REPO / relative, expected)
        print(f"Verified {relative}: {expected}", flush=True)


def finish_setup(checkpoint):
    fetch_assets(checkpoint)
    sys.path.insert(0, str(REPO))
    import torch
    from detectivesam_inference.checkpoint import load_inference_config
    from detectivesam_inference.runtime import DetectiveSAMRunner

    if checkpoint != "base-only":
        print(f"Official detector: {load_inference_config(REPO / HEADS[checkpoint][0]).img_size}px")
    print(f"Ready: {DetectiveSAMRunner.__name__}, {checkpoint}, torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
    print(f"Python: {sys.executable}")


def main():
    parser = argparse.ArgumentParser(description="Install the official DetectiveSAM release in a separate Python 3.11 venv.")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--checkpoint", choices=(*HEADS, "base-only"), default="detective_sam_sota")
    action.add_argument("--prepare-winner", action="store_true", help="Use the current environment; fetch missing public base assets and verify the winning weights.")
    action.add_argument("--verify-winner", action="store_true", help="Verify the winning deployment offline; never install or download anything.")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11):
        parser.error("Use Python 3.11 for the isolated environment")
    if args.prepare_winner or args.verify_winner:
        winner_assets(args.prepare_winner)
        return
    python = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        subprocess.run([sys.executable, "-m", "venv", str(ENV)], check=True)
    install_packages(python)
    subprocess.run([str(python), "-c", "import sys; from setup_detective_sam import finish_setup; finish_setup(sys.argv[1])",
                    args.checkpoint], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
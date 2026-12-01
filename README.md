# DUET: A Dual Horizon Pipeline for Uncertainty-Aware Tumor Segmentation

Whole-slide tumour segmentation for oral squamous cell carcinoma (OSCC) with three models:

| Model | Architecture |
|---|---|
| `cnn-seg` | ResNet34-UNet |
| `uni2h-seg` | UNI2-h + ViT-Adapter |
| `vitl-seg` | DINOv2 ViT-L + ViT-Adapter |

For every slide the pipeline saves a predicted mask (`0` background, `1` tissue, `2` tumour) and a low-resolution overlay image. With `--ood`, it also saves an out-of-distribution (OOD) score for every patch and two slide-level OOD scores.

Model weights are on Hugging Face: https://huggingface.co/harshitkalra02/DUET

---

## 1. Check system compatibility

| Requirement | Details |
|---|---|
| OS | Linux x86_64 |
| GPU | NVIDIA GPU, required for `uni2h-seg` and `vitl-seg`. Built for compute capability 7.0–9.0 (e.g. V100, T4, A100, A10/A40, RTX 30xx/40xx, L40S, H100/H200). Tested on RTX A4000, A100 and H200. Other GPUs in this range are expected to work. |
| NVIDIA driver | 525 or newer |
| Docker | Docker Engine + NVIDIA Container Toolkit |
| Disk | ~35 GB free: Docker image 23.1 GB, UNI2-h weights ~3.7 GB, DINOv2 ViT-L weights 1.2 GB, DUET weights ~0.5 GB, TCGA test slides ~3–4 GB |
| RAM | 16 GB or more recommended |
| Network | Hugging Face (model weights) and the GDC data portal (TCGA test slides) |

You do **not** need Python, CUDA or PyTorch installed on the machine. They are installed inside the Docker image when you build it (step 3).

Check that Docker can see your GPU:

```bash
sudo docker run --rm --gpus all nvidia/cuda:12.6.3-base-ubuntu24.04 nvidia-smi
```

This should print a table showing your GPU.

---

## 2. Create `.env`

Clone this repository, go into its folder, and create a file named `.env`:

```
NUM_WORKERS=<num_workers>
HF_TOKEN=<hf_token>
```

Replace everything inside `< >` and write values **without quotes** (Docker passes quotes literally).

- `NUM_WORKERS` is the number of parallel workers that read slide regions. Set it to suit your machine: check your CPU core count with `nproc` and do not go above it. If you leave the value empty, `4` is used.
- `HF_TOKEN` is a Hugging Face access token (https://huggingface.co/settings/tokens). It is used for all model weight downloads.

---

## 3. Build the Docker image

**All models** (compiles the deformable-attention op needed by `uni2h-seg` and `vitl-seg`):

```bash
sudo docker build -t squamous-eval .
```

**`cnn-seg` only** (skips compiling the op):

```bash
sudo docker build --build-arg BUILD_UNI2=0 -t squamous-eval .
```

---

## 4. Download the weights

### Model weights (Hugging Face)

1. Request access to https://huggingface.co/harshitkalra02/DUET and wait for approval.
2. Download all files (model weights and the `ood/` folder) into `model_checkpoints/`:

```bash
sudo docker run --rm --env-file .env -v $(pwd)/model_checkpoints:/app/model_checkpoints squamous-eval hf download harshitkalra02/DUET --local-dir model_checkpoints
```

```
model_checkpoints/
├── cnn-seg.pt
├── uni2h-seg.pt
├── vitl-seg.pt
└── ood/
    ├── cnn-seg/      pca.joblib  gmm_K8.joblib  thresholds.json
    ├── uni2h-seg/    pca.joblib  gmm_K8.joblib  thresholds.json
    └── vitl-seg/     pca.joblib  gmm_K8.joblib  thresholds.json
```

### Backbone weights (`uni2h-seg` and `vitl-seg` only)

`uni2h-seg` needs UNI2-h, which is gated: request access at https://huggingface.co/MahmoodLab/UNI2-h. `vitl-seg` needs DINOv2 ViT-L, which is openly available. Then:

```bash
sudo docker run --rm --env-file .env -v $(pwd)/checkpoints:/app/checkpoints squamous-eval python download_weights.py
```

The weights are saved to `checkpoints/uni2/pytorch_model.bin` (UNI2-h) and `checkpoints/dinov2_vitl14/pytorch_model.bin` (DINOv2 ViT-L).

---

## 5. Test your setup

Before running on your own slides, check that your setup reproduces our results. The test runs the models on 10 public TCGA-HNSC slides and compares the predicted masks with the reference masks in `reference/`, which were made with this pipeline.

### Download the test slides

The 10 slides are listed in `TCGA_slides_uuid.csv`. This downloads them from the GDC into `tcga_slides/` and checks every file against the GDC's md5 checksum. Slides that are already present and correct are skipped.

```bash
sudo docker run --rm -v $(pwd)/tcga_slides:/app/tcga_slides squamous-eval python download_tcga.py
```

It should end with `10/10 slides verified in tcga_slides/`.

### Predict

The test slides are listed in `test.csv`. Predict with all three models:

```bash
sudo docker run --rm --gpus all --shm-size=16g --env-file .env -v $(pwd)/model_checkpoints:/app/model_checkpoints -v $(pwd)/checkpoints:/app/checkpoints -v $(pwd)/tcga_slides:/app/tcga_slides -v $(pwd)/out:/app/out squamous-eval python run_local.py --csv test.csv --models cnn-seg uni2h-seg vitl-seg
```

To test fewer models, list only those after `--models`.

Batch size: `uni2h-seg` and `vitl-seg` use 32 patches per forward pass by default. If you get a "CUDA out of memory" error, add `--batch_size <batch_size>` with a smaller value (e.g. `16` or `8`).

### Compare with the references

```bash
for m in cnn-seg uni2h-seg vitl-seg; do
  sudo docker run --rm -v $(pwd)/out:/app/out squamous-eval python test.py --csv test.csv --new_dir out/$m/masks --old_dir reference/$m --report out/parity_$m.csv
done
```

### Reading the test result

Each slide gets one status:

| Status | Meaning |
|---|---|
| `identical` | Every pixel matches the reference |
| `match` | At least 99% of pixels match and tumour Dice is above 0.99 (small differences from a different GPU or software version) |
| `differs` | Larger difference – check your setup before trusting results |
| `missing_new` / `missing_old` | The new prediction or the reference file was not found |

---

## 6. Out-of-distribution (OOD) scores (`--ood`)

Add `--ood` to any run to also score how far each patch is from the training data. It needs the `model_checkpoints/ood/` folder from step 4.

For each patch, the model's encoder embedding is scored by its negative log-likelihood (NLL) under a Gaussian Mixture Model fitted to the training patches. Higher scores mean further from the training data.

Each mask `.npz` then also contains:

| Key | Content |
|---|---|
| `ood_patch_xy` | (N, 2) top-left x, y of every patch, in the 1 µm/px mask grid (patch size 256) |
| `ood_patch_score` | (N,) OOD score (NLL) of every patch |
| `ood_wsi_mean` | mean OOD score of the slide's patches |
| `ood_wsi_frac` | fraction of the slide's patches with a score above the training patch p95 |

`model_checkpoints/ood/<model>/thresholds.json` holds the training thresholds:

| Key | Meaning |
|---|---|
| `patch_p95`, `patch_p99` | 95th / 99th percentile of the training patch scores |
| `wsi_mean_p95`, `wsi_mean_p99` | 95th / 99th percentile of the training slides' `ood_wsi_mean` |
| `wsi_frac_p95`, `wsi_frac_p99` | 95th / 99th percentile of the training slides' `ood_wsi_frac` |

For every slide, the run prints how its two slide scores compare with the training slides, e.g.:

```
OOD: wsi mean above train p95 | wsi frac within train p95 | 18342 patches
```

`within train p95` means at or below the training p95, `above train p95` means above p95 but not above p99, and `above train p99` means above p99.

---

## 7. Inference on your own slides

Put your slides in one folder and make a CSV with one slide path per row, under a column named `slide_ref` (or add `--column <column_name>`). The paths are as seen inside the container, where the slide folder is mounted at `/slides`:

```
slide_ref
/slides/slide_1.svs
/slides/slide_2.svs
```

Run from the repository folder. Replace everything inside `< >`.

```bash
sudo docker run --rm --gpus all --shm-size=16g --env-file .env -v $(pwd)/model_checkpoints:/app/model_checkpoints -v $(pwd)/checkpoints:/app/checkpoints -v <slide_folder>:/slides -v <csv_folder>:/data -v <output_folder>:/app/out squamous-eval python run_local.py --csv /data/<csv_file_name> --models <models>
```

| Placeholder | Replace with | Example |
|---|---|---|
| `<slide_folder>` | Folder containing your slides | `/home/user/slides` |
| `<csv_folder>` | Folder containing the CSV | `/home/user/csvs` |
| `<csv_file_name>` | The CSV file name | `my_slides.csv` |
| `<output_folder>` | Where results should go | `/home/user/results` |
| `<models>` | One or more of `cnn-seg`, `uni2h-seg`, `vitl-seg` | `cnn-seg uni2h-seg` |

Folder paths must be **absolute** (e.g. `/home/user/slides`), or written as `$(pwd)/<folder>` for a folder inside the current directory. A path without a leading `/` is treated by Docker as a named volume, not your folder.

Add `--ood` for OOD scores and `--batch_size <batch_size>` if needed (see step 5).

### Output

```
<output_folder>/
└── <model>/
    ├── masks/<slide_name>.npz      key "pred_mask" (0 background, 1 tissue, 2 tumour) at 1 µm/px and with --ood also the OOD keys
    └── overlays/<slide_name>.png   prediction overlay on the slide thumbnail (1/64 scale)
```

### ACTREC users with PMA access

If you have access to ACTREC's PMA server, add `PMA_URL`, `PMA_USERNAME` and `PMA_PASSWORD` to `.env` and use `run.py` instead of `run_local.py`, with PMA slide paths in the CSV. The PMA test set is `test_pma.csv`, with references in `reference_pma/`:

```bash
sudo docker run --rm --gpus all --shm-size=16g --env-file .env -v $(pwd)/model_checkpoints:/app/model_checkpoints -v $(pwd)/checkpoints:/app/checkpoints -v $(pwd)/out_pma:/app/out squamous-eval python run.py --csv test_pma.csv --models cnn-seg uni2h-seg vitl-seg

for m in cnn-seg uni2h-seg vitl-seg; do
  sudo docker run --rm -v $(pwd)/out_pma:/app/out squamous-eval python test.py --csv test_pma.csv --new_dir out/$m/masks --old_dir reference_pma/$m --report out/parity_$m.csv
done
```

---

## License

The code in this repository is released under the Apache License 2.0 (see `LICENSE`).

Third-party code included in this repository keeps its original license:

| Files | Source | License |
|---|---|---|
| `uni_utils/uni_adapter.py` | CellVTA (https://github.com/JieZheng-ShanghaiTech/CellVTA) | Apache 2.0 modified by the Commons Clause (no selling or commercial exploitation without the authors' permission) |
| `uni_utils/adapter_modules.py` | ViT-Adapter (https://github.com/czczup/ViT-Adapter) | Apache 2.0 |
| `uni_utils/ops/` | ViT-Adapter (https://github.com/czczup/ViT-Adapter), originally from Deformable DETR (SenseTime), as stated in the file headers | Apache 2.0 |

The model weights on Hugging Face are released under CC-BY-NC-ND 4.0. The backbone weights are licensed separately by their authors: UNI2-h by MahmoodLab (CC-BY-NC-ND 4.0, with additional terms) and DINOv2 ViT-L by Meta (Apache 2.0).

## Citation

<adding-soon>
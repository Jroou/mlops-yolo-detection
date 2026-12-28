# Lab 03 notes

Environment: Ubuntu Server 26.04.1, 4 vCPU (i5-10400F), 8 GB RAM, CPU only; Python 3.14.4, torch 2.16.0+cpu, Ultralytics 8.4.264, DVC 3.68.0.
Dataset (DVC): datasets/construction-ppe-small (100 train / 30 val / 30 test, 12 classes, nfiles 321).

## Start state
- `git status`: clean, branch main; remote origin = git@github.com:Jroou/mlops-yolo-detection.git
- `dvc status`: Data and pipelines are up to date.

## Methodology checklist (lab03 PDF, 40 pages)
Mandatory:
1. 5.1 activate venv, check ultralytics
2. 5.2 CLI training (`yolo detect train`)
3. 5.3 Notebook `notebooks/lab03_yolo_training.ipynb` (7 cells)
4. 5.4 scripts: train_yolo.py, analyze_metrics.py, predict_yolo.py, prepare_artifacts.py (run all, incl. run_metadata.json, metrics_summary.json/csv, 2 plots, best epoch by mAP50-95)
5. 5.5 `dvc add artifacts/lab03/{model,metrics,plots,predictions,metadata}`, dvc status, git add *.dvc + artifacts/lab03/.gitignore
6. 5.6 git add scripts, notebook, requirements.txt; commit; push origin main
7. Report items (answers to control questions are report text, not code)

Optional / conditional:
- `pip install ...; pip freeze > requirements.txt` ("за потреби"; current requirements.txt is unpinned, ultralytics/pandas/matplotlib already listed)
- GPU variants of commands (no GPU -> not applicable)
- `dvc push` ("if remote configured") -> local remote exists, will run
- 'degraded' CPU variants (epochs=10, imgsz=416/320, batch=1): not needed, see timing

## Timing (CPU benchmark, 1 epoch, imgsz=640, batch=8, plots=False)
- train ~32 s + val ~5 s per epoch; whole run incl. startup 48 s
- Ultralytics prints "Using 0 dataloader workers" on CPU even with workers=2 (it forces 0 on CPU)
- => 20 epochs ~ 13 min per run, so the manual's primary config (epochs=20, imgsz=640, batch=8) is used with device=cpu instead of the degraded CPU config.

## Deviations from the manual (layout artifacts / Ultralytics 8.4)
- project= given as absolute path (/home/username/projects/mlops-yolo-detection/runs/...) so output goes to runs/<project>/<name>, not nested runs/detect/runs/...
- `*.cache` files created by YOLO in datasets/construction-ppe-small/labels/ are deleted after each run.

## 5.2 Console training
(see below, filled in as runs finish)

### Command (run 2026-12-28 22:20 UTC, log: runs/logs/console_train.log)
```bash
yolo detect train \
  model=yolo11n.pt \
  data=datasets/construction-ppe-small/data.yaml \
  epochs=20 imgsz=640 batch=8 device=cpu workers=2 \
  project=/home/username/projects/mlops-yolo-detection/runs/lab03_console \
  name=yolo11n_construction_ppe_small
```
- Wall time: **9m48s** (Ultralytics: 0.159 h). Run dir: `runs/lab03_console/yolo11n_construction_ppe_small/`
- Weights: `weights/best.pt`, `weights/last.pt` (5.5 MB each)
- Plots in Ultralytics 8.4 are **.svg**, not .png: `results.svg`, `confusion_matrix.svg`, `confusion_matrix_normalized.svg`, `Box{F1,P,R,PR}_curve.svg`; jpg: labels, train_batch*, val_batch*_{labels,pred}
- Final validation of best.pt (30 val imgs, 420 instances): P=0.746 R=0.571 mAP50=0.607 mAP50-95=0.397
- Weak classes: no_goggle (R=0, mAP 0), no_helmet (R=0.305), no_gloves (R=0.361); best: Person (mAP50-95 0.669), helmet (0.71)
- Epoch 1 -> 20: box_loss 1.394 -> 0.952, cls_loss 3.176 -> 0.998, dfl_loss 1.374 -> 1.035; mAP50-95 0.1225 -> 0.3971 (still rising at epoch 20: undertrained, no overfitting seen)

## 5.3 Notebook training
- File: `notebooks/lab03_yolo_training.ipynb` (7 manual cells + cache cleanup cell); executed with
  `jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/lab03_yolo_training.ipynb`
- Fixes vs manual: `os.chdir("/home/ubuntu/...")` replaced by auto-detected project root; `datasets_dir` hack not needed (data.yaml resolves from cwd); `project=str(PROJECT_DIR)` absolute; `device="cpu", workers=2` added.
- Params: epochs=20, imgsz=640, batch=8, device=cpu. Wall time **9m21s** (22:30:40 UTC start).
- Run dir: `runs/lab03_notebook/yolo11n_construction_ppe_small/` (same file set as console run)

## 5.4 Scripts
Files: `scripts/train_yolo.py`, `analyze_metrics.py`, `predict_yolo.py`, `prepare_artifacts.py` (changes vs PDF: project paths resolved against project root, `--workers`, run_metadata gets finished_at/duration, `*.cache` removal in train, `results.svg|png` fallback in prepare_artifacts, `map50(` column match in analyze, `--device` in predict).
```bash
python scripts/train_yolo.py --epochs 20 --imgsz 640 --batch 8 --device cpu --workers 2 --name yolo11n_construction_ppe_small
# project default runs/lab03_script -> runs/lab03_script/yolo11n_construction_ppe_small ; 9m08s (run_metadata duration 545.2 s)

python scripts/analyze_metrics.py --results runs/lab03_script/yolo11n_construction_ppe_small/results.csv --output-dir artifacts/lab03/metrics

python scripts/predict_yolo.py --model runs/lab03_script/yolo11n_construction_ppe_small/weights/best.pt \
  --source datasets/construction-ppe-small/images/test --conf 0.25 --project runs/lab03_prediction --name predictions_best_model
# 30 test images -> runs/lab03_prediction/predictions_best_model/ (source used: test split, manual's example used val)

python scripts/prepare_artifacts.py --run-dir runs/lab03_script/yolo11n_construction_ppe_small \
  --prediction-dir runs/lab03_prediction/predictions_best_model --output-dir artifacts/lab03 --max-predictions 5
```
Artifacts (artifacts/lab03/): model/{best,last}.pt; metrics/{results.csv, metrics_summary.json, metrics_summary.csv, precision_recall_plot.png, map_plot.png}; plots/{results,confusion_matrix,confusion_matrix_normalized}.svg; predictions/ (5 jpg); metadata/{args.yaml, run_metadata.json}

## Metrics comparison (epoch 20 = best epoch by mAP50-95 in all runs)
| run | P | R | mAP50 | mAP50-95 | box_loss | cls_loss | dfl_loss | time |
|---|---|---|---|---|---|---|---|---|
| console | 0.74341 | 0.57098 | 0.60728 | 0.39713 | 0.95241 | 0.99795 | 1.03486 | 9m48s |
| notebook | 0.74341 | 0.57098 | 0.60728 | 0.39713 | 0.95241 | 0.99795 | 1.03486 | 9m21s |
| script | 0.74341 | 0.57098 | 0.60728 | 0.39713 | 0.95241 | 0.99795 | 1.03486 | 9m08s |

All three runs give bit-identical metrics: same data, same model, same Ultralytics defaults (seed=0, deterministic=True) on CPU -> reproducible. Metric gap mAP50 0.607 vs mAP50-95 0.397 = boxes not tight at strict IoU. mAP50-95 still rising at epoch 20 (best == last), so more epochs would likely help; early stopping (patience 10) never triggered.

## 5.5 DVC
```bash
dvc add artifacts/lab03/{model,metrics,plots,predictions,metadata}   # one command each
dvc status        # Data and pipelines are up to date.
dvc push          # 22 files pushed ; dvc status -c: in sync
```
Dataset .dvc untouched; `find datasets -name '*.cache'` -> empty.

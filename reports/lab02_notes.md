# Lab 02 notes

## 5.2 Download Construction-PPE
```
2026-12-28 18:48:56 URL:https://release-assets.githubusercontent.com/github-production-release-asset/521807533/f8eac0ef-3b75-42f1-9fc0-5d6322b5c372?sp=r&sv=2018-11-09&sr=b&spr=https&se=2026-12-29T12%3A08%3A53Z&rscd=attachment%3B+filename%3Dconstruction-ppe.zip&rsct=application%2Foctet-stream&skoid=96c2d410-5711-43a1-aedd-ab1947aa7ab0&sktid=398a6654-997b-47e9-b12b-9515b896b4de&skt=2026-12-29T11%3A08%3A43Z&ske=2026-12-29T12%3A08%3A53Z&sks=b&skv=2018-11-09&sig=01n8SOvkMOOZ9I2xmvxekOZVjrM4AIQQ95M3jU8i1Ms%3D&jwt=eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzI1NiJ9.eyJpc3MiOiJnaXRodWIuY29tIiwiYXVkIjoicmVsZWFzZS1hc3NldHMuZ2l0aHVidXNlcmNvbnRlbnQuY29tIiwia2V5Ijoia2V5MSIsImV4cCI6MTc5ODU0NjY2NCwibmJmIjoxNzk4NTQzMDY0LCJwYXRoIjoicmVsZWFzZWFzc2V0cHJvZHVjdGlvbi5ibG9iLmNvcmUud2luZG93cy5uZXQifQ.H6_IQ6eNypcboQ0vfU1jvTR88j5pnBPIyn5UCDhD-xc&response-content-disposition=attachment%3B%20filename%3Dconstruction-ppe.zip&response-content-type=application%2Foctet-stream [647666037/647666037] -> "construction-ppe.zip" [1]
-rw-rw-r-- 1 username username 618M Nov  3 11:19 construction-ppe.zip
```

## Structure after unzip (archive had nested construction-ppe/ dir, flattened)
```
$ find datasets/construction-ppe -maxdepth 3 -type d | sort
datasets/construction-ppe
datasets/construction-ppe/images
datasets/construction-ppe/images/train
datasets/construction-ppe/images/val
datasets/construction-ppe/labels
datasets/construction-ppe/labels/train
datasets/construction-ppe/labels/val
$ ls datasets/construction-ppe
LICENSE.txt
README.md
data.yaml
images
labels
manifest.jsonl

$ cat datasets/construction-ppe/data.yaml
path: construction-ppe
train: images/train
val: images/val
names:
  0: helmet
  1: gloves
  2: vest
  3: boots
  4: goggles
  5: Person
  6: no_helmet
  7: no_goggle
  8: no_gloves
  9: no_boots
  10: forklift
  11: no_vest

# image counts
images/train: 800
images/val: 200
images/test: 0
# label counts
labels/train: 800
labels/val: 200
labels/test: 0
```

### Deviations from the lab manual
- Methodology expects 1416 images (1132/143/141), 11 classes incl. `none`. The downloaded archive (README.md inside) has **1000 images: 800 train / 200 val, no test split**, **12 classes** (adds forklift, no_vest; no `none`; Person has id 5, not 6).
- configs/construction-ppe.yaml uses the real class map from data.yaml (the manual's 11-class map would mislabel ids 5-11); `test:` key omitted since there is no test split.
- Label ids found in train labels: 0..11 (OK).

## .gitignore (updated per manual 5.2)
```
# Python virtual environment
.venv/
__pycache__/
*.pyc

# Environment and system files
.env
.DS_Store

# Jupyter
.ipynb_checkpoints/

# YOLO / ML artifacts
runs/
models/
*.pt
*.onnx
*.engine
*.zip
*.tar
*.tar.gz

# Datasets are tracked by DVC, not Git
/datasets/construction-ppe/
/datasets/construction-ppe-small/
!/datasets/.gitkeep
!/datasets/.gitignore
!/datasets/*.dvc

# Raw and processed data
data/raw/
data/processed/

# Smoke test downloaded image
bus.jpg
```

## 5.3 construction-ppe-small
```
$ python scripts/create_construction_ppe_subset.py
Created datasets/construction-ppe-small  (seed=42)
  train: 100 images
  val: 30 images
  test: 30 images
  test source: no test split in source: sampled from val images not used in val subset
$ find datasets/construction-ppe-small -maxdepth 3 -type d | sort
datasets/construction-ppe-small
datasets/construction-ppe-small/images
datasets/construction-ppe-small/images/test
datasets/construction-ppe-small/images/train
datasets/construction-ppe-small/images/val
datasets/construction-ppe-small/labels
datasets/construction-ppe-small/labels/test
datasets/construction-ppe-small/labels/train
datasets/construction-ppe-small/labels/val
$ cat datasets/construction-ppe-small/data.yaml
path: datasets/construction-ppe-small
train: images/train
val: images/val
test: images/test
names:
  0: helmet
  1: gloves
  2: vest
  3: boots
  4: goggles
  5: Person
  6: no_helmet
  7: no_goggle
  8: no_gloves
  9: no_boots
  10: forklift
  11: no_vest
$ cp ... configs/construction-ppe-small.yaml (done)

## 5.4 image <-> label check (counts)
images/train: 100  labels/train: 100
images/val: 30  labels/val: 30
images/test: 30  labels/test: 30
```

### Strict check (stems, class ids 0-11, bbox in [0,1], split overlap)
```
train: images=100 labels=100 stems_match=True objects=1522 empty_labels=0
val: images=30 labels=30 stems_match=True objects=420 empty_labels=0
test: images=30 labels=30 stems_match=True objects=422 empty_labels=0
train/val overlap: 0 | val/test overlap: 0 | train/test overlap: 0
invalid label rows: 0
```

## 5.3 YOLO 1-epoch smoke test (CPU)
```
$ yolo detect train model=yolo11n.pt data=datasets/construction-ppe-small/data.yaml epochs=1 imgsz=320 batch=2 device=cpu workers=2
(exit code 0; results in runs/detect/train-2; train/ from LR1 already existed)
Using 100 train, 30 val images for fraction=1.0 at imgsz=320
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 12% ━─────────── 1/8 1.3it/s 0.2s<5.6s
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 25% ━━━───────── 2/8 2.2it/s 0.5s<2.7s
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 37% ━━━━──────── 3/8 3.1it/s 0.7s<1.6s
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 50% ━━━━━━────── 4/8 3.2it/s 1.0s<1.3s
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 62% ━━━━━━━───── 5/8 3.6it/s 1.2s<0.8s
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 75% ━━━━━━━━━─── 6/8 4.2it/s 1.3s<0.5s
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 87% ━━━━━━━━━━── 7/8 4.5it/s 1.5s<0.2s
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 4.8it/s 1.7s
                   all         30        420      0.885     0.0552     0.0632     0.0257
1 epochs completed in 0.003 hours.
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 12% ━─────────── 1/8 1.0it/s 0.3s<6.7s
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 25% ━━━───────── 2/8 2.1it/s 0.5s<2.9s
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 37% ━━━━──────── 3/8 3.0it/s 0.7s<1.7s
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 50% ━━━━━━────── 4/8 3.0it/s 1.1s<1.4s
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 62% ━━━━━━━───── 5/8 3.4it/s 1.3s<0.9s
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 75% ━━━━━━━━━─── 6/8 4.3it/s 1.4s<0.5s
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 87% ━━━━━━━━━━── 7/8 4.6it/s 1.6s<0.2s
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 8/8 4.5it/s 1.8s
                   all         30        420      0.885     0.0563     0.0635     0.0259
runs/detect/train-2:
BoxF1_curve.svg
BoxPR_curve.svg
BoxP_curve.svg
BoxR_curve.svg
args.yaml
confusion_matrix.svg
confusion_matrix_normalized.svg
labels.jpg
results.csv
results.svg
train_batch0.jpg
train_batch1.jpg
train_batch2.jpg
val_batch0_labels.jpg
val_batch0_pred.jpg
val_batch1_labels.jpg
val_batch1_pred.jpg
val_batch2_labels.jpg
val_batch2_pred.jpg
weights

runs/detect/train-2/weights:
best.pt
last.pt
```

## 5.5 DVC
```
$ dvc --version
3.68.0
$ dvc init
Initialized DVC repository.

You can now commit the changes to git.

+---------------------------------------------------------------------+
|                                                                     |
|        DVC has enabled anonymous aggregate usage analytics.         |
|     Read the analytics documentation (and how to opt-out) here:     |
|             <https://dvc.org/doc/user-guide/analytics>              |
|                                                                     |
+---------------------------------------------------------------------+

What's next?
------------
- Check out the documentation: <https://dvc.org/doc>
- Get help and share ideas: <https://dvc.org/chat>
- Star us on GitHub: <https://github.com/treeverse/dvc>
dc41357 Initialize DVC
$ dvc remote add -d localstorage ~/dvc-storage/mlops-yolo-detection
Setting 'localstorage' as a default remote.
$ cat .dvc/config
[core]
    remote = localstorage
['remote "localstorage"']
    url = /home/username/dvc-storage/mlops-yolo-detection
41eccd0 Configure local DVC storage
$ dvc add datasets/construction-ppe-small

To track the changes with git, run:

	git add datasets/construction-ppe-small.dvc

To enable auto staging, run:

	dvc config core.autostage true
$ ls datasets
construction-ppe
construction-ppe-small
construction-ppe-small.dvc
$ cat datasets/construction-ppe-small.dvc
outs:
- md5: a4b991a7aa1fef20627286dec9cc5d8a.dir
  size: 105922932
  nfiles: 323
  hash: md5
  path: construction-ppe-small
$ cat datasets/.gitignore
cat: datasets/.gitignore: No such file or directory
$ git status --short
 M .gitignore
 M notebooks/01_smoke_test_yolo.ipynb
?? configs/construction-ppe-small.yaml
?? configs/construction-ppe.yaml
?? datasets/
?? reports/MLOps_LAB1_report.docx
?? reports/lab02_notes.md
?? scripts/create_construction_ppe_subset.py
```

Note: YOLO training created labels/{train,val}.cache inside the dataset (nfiles 323); removed them and re-ran dvc add.
```
$ cat datasets/construction-ppe-small.dvc
outs:
- md5: dacdb25202b4945f567b2636b62226c6.dir
  size: 105853592
  nfiles: 321
  hash: md5
  path: construction-ppe-small
```

## dvc push / status
```
$ dvc push
322 files pushed
$ dvc status
Data and pipelines are up to date.
$ dvc status -c
Cache and remote 'localstorage' are in sync.
$ du -sh ~/dvc-storage/mlops-yolo-detection
103M	/home/username/dvc-storage/mlops-yolo-detection
```

## 5.9 Dataset preview
```
notebooks/02_dataset_preview.ipynb executed via nbconvert (seeded); bboxes drawn correctly on train/val/test samples.
-rw-rw-r-- 1 username username 1.7M Dec 28 18:51 notebooks/02_dataset_preview.ipynb
-rw-rw-r-- 1 username username 1.1M Dec 28 18:51 reports/dataset_preview_example.png
```

## Skipped: 5.7 convert_coco, 5.8 AWS S3 (per task)

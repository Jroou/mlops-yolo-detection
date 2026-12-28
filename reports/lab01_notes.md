# Lab 01 notes

## 5.2 VM
```
OS: Ubuntu 26.04.1 LTS
Kernel: 7.0.0-56-generic
CPU cores: 4
RAM: 7.7Gi
Disk /: 21G
```

## Versions (before install)
```
Python 3.14.4
git version 2.53.0
```

## 5.6 git config
```
user.name=Jrou
user.email=184001700+Jroou@users.noreply.github.com
init.defaultbranch=main
```

## 5.4-5.5 versions
```
git version 2.53.0
curl 8.18.0 (x86_64-pc-linux-gnu) libcurl/8.18.0 OpenSSL/3.5.5 zlib/1.3.1 brotli/1.2.0 zstd/1.5.7 libidn2/2.3.8 libpsl/0.21.2 libssh2/1.11.1 nghttp2/1.68.0 librtmp/2.3 mit-krb5/1.22.1 OpenLDAP/2.6.13
tree v2.3.1 © 1996 - 2026 by Steve Baker, Thomas Moore, Francesc Rocher, Florian Sesser, Kyosuke Tokoro
Python 3.14.4
pip 25.1.1 from /usr/lib/python3/dist-packages/pip (python 3.14)
```

## Disk after LVM extend
```
Filesystem                         Size  Used Avail Use% Mounted on
/dev/mapper/ubuntu--vg-ubuntu--lv   43G  8.6G   32G  22% /
```

## 5.10-5.11 versions
```
yolo version: 8.4.264
torch 2.16.0+cpu CUDA False
dvc: 3.68.0
```

## 5.17 YOLO predict smoke test (CLI)
```
[KDownloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt to 'yolo11n.pt': 14% ━╸────────── 768.0KB/5.4MB 7.4MB/s 0.1s<0.6s[KDownloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt to 'yolo11n.pt': 35% ━━━━──────── 1.9/5.4MB 11.3MB/s 0.2s<0.3s[KDownloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt to 'yolo11n.pt': 56% ━━━━━━╸───── 3.0/5.4MB 11.3MB/s 0.3s<0.2s[KDownloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt to 'yolo11n.pt': 77% ━━━━━━━━━─── 4.2/5.4MB 11.3MB/s 0.4s<0.1s[KDownloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt to 'yolo11n.pt': 99% ━━━━━━━━━━━╸ 5.3/5.4MB 11.3MB/s 0.5s<0.0s[KDownloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt to 'yolo11n.pt': 100% ━━━━━━━━━━━━ 5.4MB 10.6MB/s 0.5s
Ultralytics 8.4.264 🚀 Python-3.14.4 torch-2.16.0+cpu CPU (Intel Core i5-10400F 2.90GHz)
YOLO11n summary (fused): 100 layers, 2,616,248 parameters, 0 gradients, 6.5 GFLOPs

[KDownloading https://ultralytics.com/images/bus.jpg to 'bus.jpg': 100% ━━━━━━━━━━━━ 134.2KB 3.0MB/s 0.0s
image 1/1 /home/username/projects/mlops-yolo-detection/bus.jpg: 640x480 4 persons, 1 bus, 75.2ms
Speed: 2.8ms preprocess, 75.2ms inference, 2.3ms postprocess per image at shape (1, 3, 640, 480)
Results saved to [1m/home/username/projects/mlops-yolo-detection/runs/detect/predict[0m
💡 Learn more at https://docs.ultralytics.com/modes/predict
```

## 5.18 YOLO train smoke test (COCO8)
```
 18            [-1, 13]  1         0  ultralytics.nn.modules.conv.Concat           [1]                           
 19                  -1  1     86720  ultralytics.nn.modules.block.C3k2            [192, 128, 1, False]          
 20                  -1  1    147712  ultralytics.nn.modules.conv.Conv             [128, 128, 3, 2]              
 21            [-1, 10]  1         0  ultralytics.nn.modules.conv.Concat           [1]                           
 22                  -1  1    378880  ultralytics.nn.modules.block.C3k2            [384, 256, 1, True]           
 23        [16, 19, 22]  1    464912  ultralytics.nn.modules.head.Detect           [80, 16, None, [64, 128, 256]]
YOLO11n summary: 181 layers, 2,624,080 parameters, 2,624,064 gradients, 6.7 GFLOPs
Transferred 499/499 items from pretrained weights
Freezing layer 'model.23.dfl.conv.weight'
train: Fast image access ✅ (ping: 0.0±0.0 ms, read: 2440.8±613.4 MB/s, size: 50.0 KB)
train: New cache created: /home/username/projects/datasets/coco8/labels/train.cache
val: Fast image access ✅ (ping: 0.0±0.0 ms, read: 2249.3±1032.8 MB/s, size: 54.0 KB)
val: New cache created: /home/username/projects/datasets/coco8/labels/val.cache
optimizer: 'optimizer=auto' found, ignoring 'lr0=0.01' and determining best 'optimizer' and 'lr0' automatically... 
optimizer: AdamW(lr=0.000119, momentum=0.9) with parameter groups 81 weight(decay=0.0), 88 weight(decay=0.0005), 87 bias(decay=0.0)
Plotting labels to /home/username/projects/mlops-yolo-detection/runs/detect/train/labels.jpg...
Using 4 train, 4 val images for fraction=1.0 at imgsz=320
Using 0 dataloader workers
Logging results to /home/username/projects/mlops-yolo-detection/runs/detect/train
Starting training for 1 epochs...
Closing dataloader mosaic
      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
        1/1         0G      1.246       2.51      1.267          9        320: 0% ──────────── 0/2  0.4s
                   all          4         17      0.644      0.583      0.645      0.415
1 epochs completed in 0.001 hours.
Optimizer stripped from /home/username/projects/mlops-yolo-detection/runs/detect/train/weights/last.pt, 5.5MB
Optimizer stripped from /home/username/projects/mlops-yolo-detection/runs/detect/train/weights/best.pt, 5.5MB
Validating /home/username/projects/mlops-yolo-detection/runs/detect/train/weights/best.pt...
Ultralytics 8.4.264 🚀 Python-3.14.4 torch-2.16.0+cpu CPU (Intel Core i5-10400F 2.90GHz)
YOLO11n summary (fused): 100 layers, 2,616,248 parameters, 0 gradients, 6.5 GFLOPs
                   all          4         17      0.644      0.583      0.645      0.415
                person          3         10      0.234        0.5      0.364      0.159
                   dog          1          1       0.41          1          1        0.5
                 horse          1          2      0.696          1          1      0.525
              elephant          1          2          1          0      0.505      0.303
              umbrella          1          1      0.526          1          1          1
          potted plant          1          1          1          0          0          0
Speed: 0.1ms preprocess, 25.0ms inference, 0.0ms loss, 0.4ms postprocess per image
Results saved to /home/username/projects/mlops-yolo-detection/runs/detect/train
💡 Learn more at https://docs.ultralytics.com/modes/train
```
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
val_batch0_labels.jpg
val_batch0_pred.jpg
weights

## 5.19 predict.py
```


image 1/1 /home/username/projects/mlops-yolo-detection/bus.jpg: 640x480 4 persons, 1 bus, 91.0ms
Speed: 6.8ms preprocess, 91.0ms inference, 2.2ms postprocess per image at shape (1, 3, 640, 480)
Results saved to /home/username/projects/mlops-yolo-detection/runs/detect/runs/smoke_predict
Smoke test completed.
Number of result objects: 1
```

(rerun: project path made absolute so output lands in runs/smoke_predict)
```


image 1/1 /home/username/projects/mlops-yolo-detection/bus.jpg: 640x480 4 persons, 1 bus, 89.5ms
Speed: 8.2ms preprocess, 89.5ms inference, 2.4ms postprocess per image at shape (1, 3, 640, 480)
Results saved to /home/username/projects/mlops-yolo-detection/runs/smoke_predict
Smoke test completed.
Number of result objects: 1
```

## 5.20 Docker
```
Docker version 29.10.2, build 57d3ebd
Unable to find image 'hello-world:latest' locally
latest: Pulling from library/hello-world
4f55086f7dd0: Pulling fs layer
4f55086f7dd0: Download complete
4f55086f7dd0: Pull complete
d5e71e642bf5: Download complete
Python 3.11.18
```

hello-world full output:
```

Hello from Docker!
This message shows that your installation appears to be working correctly.

To generate this message, Docker took the following steps:
```

## 5.8 tree -L 2
```
.
├── configs
├── data
│   ├── processed
│   ├── raw
│   └── samples
├── datasets
│   └── construction-ppe
├── docker
├── models
├── notebooks
│   └── 01_smoke_test_yolo.ipynb
├── README.md
├── reports
│   └── lab01_notes.md
├── requirements.txt
├── runs
│   ├── detect
│   └── smoke_predict
├── scripts
├── src
│   └── predict.py
├── tests
└── yolo11n.pt

18 directories, 6 files
```

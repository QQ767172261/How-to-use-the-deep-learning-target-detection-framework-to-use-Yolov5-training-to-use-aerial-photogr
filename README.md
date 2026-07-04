深度学习目标检测框架使用Yolov5训练使用航拍工程车识别检测数据集 识别挖掘机推土机叉车压路机 打桩机 起重机工程车数据集10类
—— 航拍工程车识别检测数据集 yolo数据集 共650张![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/70224ee32d5241f182730c351a642707.png)

 标注名称以及数量:
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f22833b7a5ef48f199aea45bcce9bbf2.png)


好的，我们将基于航拍工程车识别检测数据集进行目标检测任务。数据集包含650张图片，并且已经标注为YOLO格式。具体类别及其数量如下：![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3742c3454d1b4cb6a2dfc9443fb2dffe.png)


- `bulldozer`: 65
- `concrete-mixer`: 136
- `concrete-pump`: 12
- `dump-truck`: 291
- `excavator`: 69
- `forklift`: 10
- `lifting-equipment`: 32
- `piling-machine`: 56
- `roller`: 6
- `tower-crane`: 206

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a71a3cf155e44374ad1f0ad9ef355929.png)
### 环境准备
以下文章及代码仅供参考：

确保您已经安装了以下软件和库：
- Python 3.8 或更高版本
- PyTorch 1.9 或更高版本
- torchvision 0.10 或更高版本
- OpenCV
- numpy
- pandas
- matplotlib
- albumentations（用于数据增强）

您可以使用以下命令安装所需的Python库：

```bash
pip install torch torchvision opencv-python numpy pandas matplotlib albumentations
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/dbf11c588252432789d8f93a3d60b771.png)

### 数据集准备

假设您的数据集已经按照YOLO格式组织好，并且包含训练集、验证集和测试集。以下是数据集的预期结构：

```
datasets/
└── construction_equipment/
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── labels/
        ├── train/
        ├── val/
        └── test/
```

同时，有一个 `classes.txt` 文件包含类别名称，每行一个类别名称。

#### 类别文件 (`classes.txt`)

```
bulldozer
concrete-mixer
concrete-pump
dump-truck
excavator
forklift
lifting-equipment
piling-machine
roller
tower-crane
```
bulldozer：推土机
concrete - mixer：混凝土搅拌机
concrete - pump：混凝土泵
dump - truck：自卸卡车
excavator：挖掘机
forklift：叉车
lifting - equipment：起重设备
piling - machine：打桩机
roller：压路机
tower - crane：塔式起重机
### 划分数据集的脚本

假设您已经有了一个脚本来划分数据集，我们将其命名为 `split_dataset.py`。以下是一个示例脚本：

```python
[<title="Data Splitting Script">]
import os
import shutil
import random
from sklearn.model_selection import train_test_split

def create_directory_structure(root_dir):
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(root_dir, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(root_dir, 'labels', split), exist_ok=True)

def move_files(source_img_dir, source_label_dir, dest_img_dir, dest_label_dir, files):
    for file in files:
        img_file = f"{file}.jpg"
        label_file = f"{file}.txt"
        shutil.move(os.path.join(source_img_dir, img_file), os.path.join(dest_img_dir, img_file))
        shutil.move(os.path.join(source_label_dir, label_file), os.path.join(dest_label_dir, label_file))

def split_dataset(data_root, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    image_files = [os.path.splitext(f)[0] for f in os.listdir(os.path.join(data_root, 'images')) if f.endswith('.jpg')]
    
    # Shuffle the files
    random.shuffle(image_files)
    
    # Split the files
    train_files, temp_files = train_test_split(image_files, test_size=(1 - train_ratio))
    val_files, test_files = train_test_split(temp_files, test_size=test_ratio / (val_ratio + test_ratio))
    
    # Move files to respective directories
    move_files(os.path.join(data_root, 'images'), os.path.join(data_root, 'labels'),
               os.path.join(data_root, 'images/train'), os.path.join(data_root, 'labels/train'), train_files)
    move_files(os.path.join(data_root, 'images'), os.path.join(data_root, 'labels'),
               os.path.join(data_root, 'images/val'), os.path.join(data_root, 'labels/val'), val_files)
    move_files(os.path.join(data_root, 'images'), os.path.join(data_root, 'labels'),
               os.path.join(data_root, 'images/test'), os.path.join(data_root, 'labels/test'), test_files)

if __name__ == '__main__':
    data_root = '../datasets/construction_equipment/'
    create_directory_structure(data_root)
    split_dataset(data_root)
```

### 模型训练

我们将使用YOLOv5进行训练。首先，克隆YOLOv5仓库并设置环境。

```bash
git clone https://github.com/ultralytics/yolov5.git
cd yolov5
pip install -r requirements.txt
```

#### 准备配置文件

创建一个 `hyp.scratch.yaml` 文件来定义超参数：

```yaml
# Hyperparameters for YOLOv5 training from scratch
lr0: 0.01  # initial learning rate (SGD=1E-2, Adam=1E-3)
lrf: 0.1  # final OneCycleLR learning rate (lr0 * lrf)
momentum: 0.937  # SGD momentum/Adam beta1
weight_decay: 0.0005  # optimizer weight decay 5e-4
warmup_epochs: 3.0  # warmup epochs (fractions ok)
warmup_momentum: 0.8  # warmup initial momentum
warmup_bias_lr: 0.1  # warmup initial bias lr
box: 0.05  # box loss gain
cls: 0.5  # cls loss gain
cls_pw: 1.0  # cls BCELoss positive_weight
obj: 1.0  # obj loss gain (scale with pixels)
obj_pw: 1.0  # obj BCELoss positive_weight
iou_t: 0.20  # IoU training threshold
anchor_t: 4.0  # anchor-multiple threshold
fl_gamma: 0.0  # focal loss gamma (efficientDet default gamma=1.5)
hsv_h: 0.015  # image HSV-Hue augmentation (fraction)
hsv_s: 0.7  # image HSV-Saturation augmentation (fraction)
hsv_v: 0.4  # image HSV-Value augmentation (fraction)
degrees: 0.0  # image rotation (+/- deg)
translate: 0.1  # image translation (+/- fraction)
scale: 0.5  # image scale (+/- gain)
shear: 0.0  # image shear (+/- deg)
perspective: 0.0  # image perspective (+/- fraction), range 0-0.001
flipud: 0.0  # image flip up-down (probability)
fliplr: 0.5  # image flip left-right (probability)
mosaic: 1.0  # image mosaic (probability)
mixup: 0.0  # image mixup (probability)
copy_paste: 0.0  # segment copy-paste (probability)
paste_in: 0.0  # segment paste-in (probability)
rect: 0  # rectangular training
resume: false  # resume training from last checkpoint
nosave: false  # only save final checkpoint
noval: false  # only validate final epoch
noautoanchor: true  # disable AutoAnchor
evolve: false  # evolve hyperparameters
bucket: ''  # gsutil bucket
cache_images: false  # cache images for faster training
image_weights: false  # use weighted image selection for training
single_cls: false  # train multi-class data as single-class
optimizer: SGD  # optimizer: SGD or AdamW
sync_bn: false  # use SyncBatchNorm, only available in DDP mode
workers: 8  # dataloader workers (max is number of CPU cores)
freeze: 0  # freeze first n layers
v5_metric: true  # assume maximum recall as 1.0 in AP calculation
multi_scale: true  # vary input size between 320 and 640 pixels
rect_training: false  # rectangular training
cos_lr: false  # cosine LR scheduler
close_mosaic: 1000  # close mosaic border
scales: [0.5, 1.5]  # image size scales
augment: true  # augment data
verbose: false  # verbose print
seed: 0  # random seed for reproducibility
local_rank: -1  # ddp device id (-1 for single gpu train)
entity: null  # W&B entity
upload_dataset: False  # upload dataset as W&B artifact table
bbox_interval: -1  # W&B bounding box logging interval
artifact_alias: latest  # version of dataset artifact to use
project: runs/train  # save results to project/name
exist_ok: false  # existing project/name ok, do not increment
quad: false  # quadrilateral anchors
linear_assignment: false  # use linear assignment for NMS
```

创建一个 `data.yaml` 文件来定义数据集路径和类别：

```yaml
train: ../datasets/construction_equipment/images/train/
val: ../datasets/construction_equipment/images/val/

nc: 10  # number of classes
names: ['bulldozer', 'concrete-mixer', 'concrete-pump', 'dump-truck', 'excavator', 'forklift', 'lifting-equipment', 'piling-machine', 'roller', 'tower-crane']  # list of class names
```

#### 训练模型

使用以下命令开始训练：

```bash
python train.py --img 640 --batch 16 --epochs 50 --data data.yaml --cfg yolov5s.yaml --weights yolov5s.pt --hyp hyp.scratch.yaml
```

### 结果评估

训练完成后，可以使用以下命令评估模型性能：

```bash
python val.py --data data.yaml --weights runs/train/exp/weights/best.pt --task test
```

### 使用说明

1. **配置路径**：
   - 确保 `datasets/construction_equipment/` 目录结构正确。
   - 确保 `data.yaml` 中的路径和类别名称正确。

2. **运行脚本**：
   - 在终端中依次运行数据分割脚本、训练脚本和评估脚本。

3. **注意事项**：
   - 根据需要调整超参数和训练设置。
   - 可以通过修改 `data.yaml` 中的 `cfg` 参数来选择不同的YOLOv5模型架构（如 `yolov5m.yaml`, `yolov5l.yaml`, `yolov5x.yaml`）。

### 示例

假设您的数据集文件夹结构如下：
```
datasets/
└── construction_equipment/
    ├── images/
    │   ├── all/
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── labels/
        ├── all/
        ├── train/
        ├── val/
        └── test/
```

并且 `all/` 目录包含所有的图片和对应的TXT标注文件。运行上述脚本后，您可以查看训练日志和最终的模型权重文件。



 

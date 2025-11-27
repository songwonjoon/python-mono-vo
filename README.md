# python-mono-vo

> Original repository: https://github.com/avisingh599/mono-vo

- Uses KITTI dataset
- Detects FAST keypoints and tracks them using KLT tracker
- Estimates camera motion using Essential Matrix
- Scale recovery via Ground truth motion data

---

## How to build

Requirements: OpenCV, Numpy

```bash
python3 -m venv ~/venv/monovo
source ~/venv/monovo/bin/activate
pip install -r requirements.txt
```

## How to run

```bash
python3 vo.py path_to_image_folder path_to_gt_motion_txt_file
```

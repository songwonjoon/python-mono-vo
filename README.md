# python-mono-vo

> Original repository: https://github.com/avisingh599/mono-vo
> 
> reference repository: [https://github.com/chang95/fastcampus_slam_codes/tree/main/5_5](https://github.com/changh95/fastcampus_slam_codes/tree/main/5_5)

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

---

## Output

<img width="1599" height="998" alt="image" src="https://github.com/user-attachments/assets/caa27a3a-c3dc-4d99-bf0b-b0cdc5381cc6" />

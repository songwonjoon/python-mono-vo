"""
The MIT License

Copyright (c) 2015 Avi Singh

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

import sys
import time
import cv2
import numpy as np
import math


class VisualOdometry:
    def __init__(self):
        self.MAX_FRAME = 1000
        self.MIN_NUM_FEAT = 2000

    def feature_detection(self, img):
        """FAST 특징점 검출"""
        fast = cv2.FastFeatureDetector_create(
            threshold=20,
            nonmaxSuppression=True
        )
        keypoints = fast.detect(img, None)
        points = np.array([kp.pt for kp in keypoints], dtype=np.float32)
        return points
    
    def feature_tracking(self, img_1, img_2, points1):
        """특징점 추적"""
        points2, status, err = cv2.calcOpticalFlowPyrLK(
            img_1, img_2, points1, None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
            flags=0,
            minEigThreshold=0.001
        )
        
        valid_points1 = []
        valid_points2 = []
        
        for i in range(len(status)):
            if status[i] == 1:
                pt = points2[i][0]
                if pt[0] >= 0 and pt[1] >= 0:
                    valid_points1.append(points1[i])
                    valid_points2.append(points2[i])
        
        return (np.array(valid_points1, dtype=np.float32).reshape(-1, 1, 2),
                np.array(valid_points2, dtype=np.float32).reshape(-1, 1, 2))
    
    def get_absolute_scale(self, path, frame_id):
        """Ground truth 포즈로부터 절대 스케일 계산"""
        try:
            with open(path, 'r') as f:
                lines = f.readlines()
                
            if frame_id >= len(lines) or frame_id < 1:
                return 1.0
                
            # 현재 프레임과 이전 프레임의 포즈 읽기
            prev_line = lines[frame_id - 1].strip().split()
            curr_line = lines[frame_id].strip().split()
            
            if len(prev_line) < 12 or len(curr_line) < 12:
                return 1.0
            
            # 변환 행렬에서 위치 추출 (4번째, 8번째, 12번째 값)
            x_prev, y_prev, z_prev = float(prev_line[3]), float(prev_line[7]), float(prev_line[11])
            x_curr, y_curr, z_curr = float(curr_line[3]), float(curr_line[7]), float(curr_line[11])
            
            # 유클리드 거리 계산
            scale = math.sqrt((x_curr - x_prev)**2 + (y_curr - y_prev)**2 + (z_curr - z_prev)**2)
            
            return scale
            
        except (FileNotFoundError, IOError) as e:
            print(f"Ground truth 파일을 읽을 수 없습니다: {e}")
            return 1.0


def main():
    if len(sys.argv) != 3:
        print("Usage: python vo.py path_to_images path_to_gt_poses_txt")
        print("Example: python vo.py /path/to/images /path/to/poses.txt")
        return -1
    
    vo = VisualOdometry()
    
    path_to_dataset = sys.argv[1]
    pose_path = sys.argv[2]
    
    # KITTI 카메라 내부 파라미터
    focal = 718.8560
    pp = (607.1928, 185.2157)
    
    # 이미지 경로 패턴
    img_path = path_to_dataset + "/{:06d}.png"
    
    # 첫 두 프레임 읽기
    img_1_c = cv2.imread(img_path.format(0))
    img_2_c = cv2.imread(img_path.format(1))
    
    if img_1_c is None or img_2_c is None:
        print("Error: 이미지를 읽을 수 없습니다. 경로를 확인하세요.")
        return -1
    
    # 그레이스케일 변환
    img_1 = cv2.cvtColor(img_1_c, cv2.COLOR_BGR2GRAY)
    img_2 = cv2.cvtColor(img_2_c, cv2.COLOR_BGR2GRAY)
    
    # 초기 특징점 검출 및 추적
    points1 = vo.feature_detection(img_1)
    points1 = points1.reshape(-1, 1, 2)
    
    # 특징점 추적
    points1, points2 = vo.feature_tracking(img_1, img_2, points1)
    
    # Essential Matrix로부터 초기 포즈 계산
    E, mask = cv2.findEssentialMat(
        points2, points1,
        focal=focal, pp=pp,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=1.0
    )
    
    _, R, t, mask = cv2.recoverPose(
        E, points2, points1,
        focal=focal, pp=pp
    )
    
    # 초기화
    prev_img = img_2.copy()
    prev_pts = points2.copy()
    
    R_f = R.copy()
    t_f = t.copy()
    
    # 시각화 설정
    cv2.namedWindow("Road facing camera", cv2.WINDOW_AUTOSIZE)
    cv2.namedWindow("Trajectory", cv2.WINDOW_AUTOSIZE)
    
    traj = np.zeros((600, 600, 3), dtype=np.uint8)
    
    print("Processing frames...")
    start_time = time.time()
    
    for num_frame in range(2, vo.MAX_FRAME):
        filename = img_path.format(num_frame)
        curr_img_c = cv2.imread(filename)
        
        if curr_img_c is None:
            print(f"프레임 {num_frame}에서 종료")
            break
        
        curr_img = cv2.cvtColor(curr_img_c, cv2.COLOR_BGR2GRAY)
        
        # 특징점 추적
        prev_pts, curr_pts = vo.feature_tracking(prev_img, curr_img, prev_pts)
        
        # 특징점이 충분하지 않으면 재검출
        if len(curr_pts) < vo.MIN_NUM_FEAT:
            print(f"프레임 {num_frame}: 특징점 재검출 ({len(curr_pts)} -> ", end="")
            new_pts = vo.feature_detection(prev_img)
            prev_pts = new_pts.reshape(-1, 1, 2)
            
            prev_pts, curr_pts = vo.feature_tracking(prev_img, curr_img, prev_pts)
            print(f"{len(curr_pts)})")
        
        # Essential Matrix 계산 및 포즈 복원
        if len(curr_pts) >= 8:  # 최소 8개 점 필요
            E, mask = cv2.findEssentialMat(
                curr_pts, prev_pts,
                focal=focal, pp=pp,
                method=cv2.RANSAC,
                prob=0.999,
                threshold=1.0
            )
            
            _, R, t, mask = cv2.recoverPose(
                E, curr_pts, prev_pts,
                focal=focal, pp=pp
            )
            
            # 절대 스케일 계산
            scale = vo.get_absolute_scale(pose_path, num_frame)
            
            if (scale > 0.1) and (t[2] > t[0]) and (t[2] > t[1]):
                t_f = t_f + scale * (R_f @ t)
                R_f = R @ R_f
        
        # 다음 프레임을 위한 업데이트
        prev_img = curr_img.copy()
        prev_pts = curr_pts.copy()
        
        # 궤적 그리기
        x = int(t_f[0].item()) + 300
        y = int(-t_f[2].item()) + 590
        cv2.circle(traj, (x, y), 1, (0, 0, 255), 2)
        
        # 좌표 텍스트
        text = f"Coordinates: x = {t_f[0].item():.2f}m y = {t_f[1].item():.2f}m z = {t_f[2].item():.2f}m"
        cv2.rectangle(traj, (10, 30), (550, 50), (0, 0, 0), cv2.FILLED)
        cv2.putText(traj, text, (10, 50), cv2.FONT_HERSHEY_PLAIN, 1, 
                   (255, 255, 255), 1, 8)
        
        # 특징점 시각화
        vis_img = curr_img_c.copy()
        for pt in curr_pts.reshape(-1, 2):
            cv2.circle(vis_img, tuple(pt.astype(int)), 2, (0, 255, 0), -1)
        
        cv2.imshow("Road facing camera", vis_img)
        cv2.imshow("Trajectory", traj)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("사용자가 종료함")
            break
        elif key == ord('s'):
            cv2.imwrite(f"trajectory_{num_frame}.png", traj)
            print(f"궤적 저장: trajectory_{num_frame}.png")
    
    elapsed = time.time() - start_time
    print(f"\n처리 완료!")
    print(f"총 소요 시간: {elapsed:.2f}초")
    print(f"평균 FPS: {num_frame/elapsed:.2f}")
    
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
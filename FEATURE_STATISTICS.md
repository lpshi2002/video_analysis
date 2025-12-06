# Feature Statistics Report (ko-interview-vision)

Statistics and interpretation guide for **non-verbal interview features** extracted by `merge.py` (ko-interview-vision).

본 문서는 웹캠 기반 면접 분석 스크립트에서 사용되는 **시선/표정/움직임 피처 구조와 통계 기준**을 정리한 것입니다.

---

## 1. Dataset Overview

현재 스크립트(`merge.py`)는 **실시간 웹캠 분석** 및 **단일 세션 요약**을 수행합니다.  
ko-liwc처럼 하나의 대형 인터뷰 말뭉치에서 모든 통계를 뽑은 것은 아니고, 아래처럼 **출처가 분리**됩니다.

- **Eye contact / Nod**
  - 현재 **전용 데이터셋이 없습니다.**
  - eye contact 비율에 대한 평균/표준편차는 논문(Acarturk et al., 2021; Esmer, 2022)에서 보고된 값을 **규범값(norm)** 으로 차용합니다.
- **Smile (표정)**
  - 약 **1,040개**의 한국어 얼굴 영상 샘플에서 per-video 평균 미소 점수를 수집하여 통계를 계산했습니다.
  - 각 샘플은 **유튜브 클립에서 추출된 “사람 한 명이 카메라 앞에서 말하는 영상”**입니다.
  - 이 데이터는 **실제 면접 장면이 아니므로, 면접 맥락에 그대로 일반화하기에는 한계**가 있음을 명시합니다.

> ⚠️ 정리:  
> - eye contact / nod: **문헌 기반 규범값만 존재, 자체 데이터셋 분포는 아직 없음**  
> - smile: **약 1,040개의 유튜브 1인 화자 영상에서 추출한 분포이며, 면접 상황과는 다른 도메인**이므로 해석에 주의 필요

---

## 2. Target Session Features

현 버전 스크립트에서 **세션 요약에 실제로 출력되는 핵심 피처**는 다음과 같습니다.

| Feature Name        | Description                                        | Level   | Notes                                   |
|---------------------|----------------------------------------------------|---------|-----------------------------------------|
| `eye_contact_ratio` | 얼굴이 검출된 프레임 중 아이컨택으로 판정된 비율 (0~1) | session | mean/std는 외부 논문 통계를 사용        |
| `z_eye`             | `eye_contact_ratio`의 Z-Score                     | session | μ=0.70, σ=0.15 기준                     |
| `avg_smile_0_100`   | 평균 미소 강도 (0~100, Duchenne smile 기반)       | session | 약 1,040개 유튜브 영상 기반 통계        |
| `nod_count`         | 끄덕임 횟수                                        | session | 아직 대규모 통계 없음 (TBD)            |

---

## 3. Eye-contact Z-Score Interpretation Guide

### 3.1 Z-Score Formula

```text
z_eye = (eye_contact_ratio - μ) / σ
      = (eye_contact_ratio - 0.70) / 0.15
```

- `μ = 0.70`, `σ = 0.15`는
  - Acarturk et al. (2021)의 모의 면접 시선 분석,
  - Esmer (2022)의 VR 기반 시선 모델링 실험에서 보고된
  **평균적인 시선 유지/회피 비율 범위**를 참조해 설정한 규범값입니다.

### 3.2 Z-Score Threshold Table (eye_contact_ratio)

정규분포를 가정했을 때, z-score에 따른 해석은 다음과 같습니다.

| Z-Score   | Interpretation                 | Approx. Percentile | eye_contact_ratio 예시 |
|-----------|--------------------------------|--------------------|------------------------|
| z > +2    | 매우 높음 (상위 그룹)         | P97.7+             | ≥ 1.00 (상한 클리핑)   |
| z > +1    | 높음                           | P84+               | > 0.85                 |
| z ≈ 0     | 평균                           | P50                | ≈ 0.70                 |
| z < -1    | 낮음                           | P16-               | < 0.55                 |
| z < -2    | 매우 낮음 (시선 회피 빈번)    | P2.3-              | < 0.40                 |

> ⚠️ `eye_contact_ratio`는 0~1 범위로 클리핑되므로,  
> 이론적으로 z > +2에 해당하는 값은 1.0에 수렴합니다.

---

## 4. Geometry-based Eye-contact Logic (Ye et al. 기반)

### 4.1 8D Geometry Feature (`compute_gaze_features_ye`)

`merge.py`는 Ye et al.의 **Geometry-based Eye Gaze Detection** 구조를 따라  
프레임 단위로 다음 8차원 벡터를 계산합니다.

```python
feats = [PPx, PPy, RX, RY, Hf, Wf, PME_x, PME_y]
```

| Index | Name   | Description                                           |
|-------|--------|-------------------------------------------------------|
| 0     | PPx    | 양 눈 pupil의 수평 위치 편차 (얼굴 너비로 정규화)    |
| 1     | PPy    | 양 눈 pupil의 수직 위치 편차 (얼굴 높이로 정규화)    |
| 2     | RX     | 얼굴 상하 회전(head pitch)에 대응하는 비율           |
| 3     | RY     | 얼굴 좌우 회전(head yaw)에 대응하는 비율             |
| 4     | Hf     | 얼굴 높이(눈-코 사이의 3D 거리)                      |
| 5     | Wf     | 얼굴 너비(좌/우 눈 안쪽 꼬리 사이 3D 거리)           |
| 6     | PME_x  | 이미지 내 얼굴 중앙(눈 사이)의 x 좌표                |
| 7     | PME_y  | 이미지 내 얼굴 중앙(눈 사이)의 y 좌표                |

### 4.2 중앙 캘리브레이션 → 기준 분포 추정

`run_center_calibration()` 단계에서, 사용자가 화면 중앙 점을 바라보는 동안  
위 8D 벡터를 여러 프레임에 걸쳐 수집하고 다음을 계산합니다.

```python
mean_feat = feats.mean(axis=0)  # μ (8D)
std_feat  = feats.std(axis=0)   # σ (8D)
```

이는 Ye et al.의 논문에서 **“정면 응시(gaze-on-target)” 상태의 기준 분포를 학습**하는 단계에 해당합니다.

### 4.3 프레임 단위 Eye-contact Score (`eye_contact_from_features_ye`)

새로운 프레임에서 얻은 `feat`에 대해:

```text
z = (feat - mean_feat) / std_feat

z_PPx = z[0]
z_PPy = z[1]
z_RX  = z[2]
z_RY  = z[3]

dev_eye  = sqrt(z_PPx**2 + z_PPy**2)   # 눈동자 기준 편차
dev_head = sqrt(z_RX**2   + z_RY**2)   # 머리 회전 기준 편차
```

- `dev_eye`, `dev_head`가 각각 임계값(thr_eye, thr_head) 이하이면
  - **해당 프레임을 eye-contact로 판정** (`is_contact = True`)
- 동시에, Ye et al.의 분류기를 대신해 **연속적인 스코어**를 정의합니다.

```python
score_eye  = max(0, 1 - dev_eye  / thr_eye)
score_head = max(0, 1 - dev_head / thr_head)
final_score = 0.7 * score_eye + 0.3 * score_head
```

- `final_score ∈ [0, 1]` : 1에 가까울수록 “정면에 가깝다”는 의미
- `is_contact`는 이 score와 편차를 이용한 **Rule-based 이진 판정 결과**입니다.

> 📌 요약:  
> Ye et al.의 흐름을 그대로 따라  
> **(1) 정면 캘리브레이션 → (2) z-score 기반 편차 계산 → (3) Threshold로 eye-contact 판정**  
> 을 수행하며, 분류기 대신 단순한 규칙 기반 로직을 채택하고 있습니다.

---

## 5. Smile Statistics

### 5.1 Dataset

- 샘플 수: **약 1,040개 영상**
- 출처: **유튜브 클립**
- 내용: **각 영상마다 사람 한 명이 카메라 앞에서 말하는 장면**
- 참고: 면접 상황이 아닌 **일반 화자 영상**이므로,
  - “면접에서의 자연스러운 미소 수준”이라기보다는  
  - “유튜브 1인 화자 영상 환경에서의 평균적인 미소 강도”에 가깝습니다.

### 5.2 Distribution

아래는 per-video 평균 미소 점수(`avg_smile_0_100`)의 분포입니다.  
(0~100 스케일, Duchenne smile 기반 스코어)

![Smile score distribution (per-video mean)](smile_hist.png)

- 파란 히스토그램: 각 영상의 평균 미소 점수 분포
- 주황 곡선: 정규분포 근사 `N(32.93, 17.72^2)`

### 5.3 Summary Statistics

위 데이터셋에서 얻은 통계는 다음과 같습니다.

| Metric | Value          |
|--------|----------------|
| N      | ≈ 1,040 videos |
| Mean   | **32.93 / 100**|
| Std    | **17.72**      |

> ⚠️ 이 데이터셋은 **실제 면접 장면이 아니므로**,  
> 본 리포트의 Smile 통계는  
> - “초기 기준(initial norm)” 혹은  
> - “타 도메인(유튜브 1인 화자)의 평균 미소 수준”으로 해석하는 것이 안전합니다.  
> 실제 면접 데이터셋이 확보되면, 이 값을 대체하거나 보정하는 것이 권장됩니다.

### 5.4 Z-Score Thresholds for Smile

위 평균/표준편차를 기준으로, z-score와 값의 대응 관계는 다음과 같습니다.

| Z-Score | Smile Score (0~100) | Interpretation (비공식 가이드)      |
|---------|----------------------|-------------------------------------|
| z ≈ -2  | ~ 0 (clip from -2.51)| 매우 무표정 / 거의 웃지 않음        |
| z ≈ -1  | ≈ 15.21              | 평균보다 확실히 적게 웃음           |
| z ≈ 0   | ≈ 32.93              | 평균적인 수준의 미소                |
| z ≈ +1  | ≈ 50.65              | 평균보다 자주 / 크게 웃음           |
| z ≈ +2  | ≈ 68.37              | 매우 자주 / 크게 웃음               |

z-score 공식은 다음과 같습니다.

```text
z_smile = (avg_smile_0_100 - 32.93) / 17.72
```

현재 코드에는 이 값을 바로 사용하지 않고,  
추후 면접 데이터셋이 확보되면 **새로운 규범값으로 교체하거나 보정용 참고값**으로 활용할 수 있습니다.

---

## 6. Nod & Lean Forward

### 6.1 Nod (끄덕임)

```python
def detect_nod(pitch_list):
    if len(pitch_list) < 2:
        return False
    if pitch_list[-1] > DOWN_TH:
        return False
    recent = pitch_list[-MAX_NOD_FRAMES:]
    went_up = any(p > UP_TH for p in recent)
    return went_up
```

- pitch(고개 각도) 이력을 보고
  - 일정 프레임 수(MAX_NOD_FRAMES) 안에서
  - `UP_TH` 이상 위로 갔다가, 마지막에 `DOWN_TH` 아래로 숙여져 있으면
  - **끄덕임 1회로 카운트**

현재 상수(예시):

```python
DOWN_TH = -0.10
UP_TH   = -0.05
MAX_NOD_FRAMES = 240  # 약 1초(30fps 기준)
```

> ⚠️ `nod_count`에 대한 자체 데이터셋 기반 통계는 **아직 없습니다.**  
> 세션 길이와 질문 개수에 따라 크게 달라지므로,  
> 나중에 “분당 nod 회수” 같은 정규화 피처를 정의하는 것이 좋습니다.

### 6.2 Lean Forward (앞으로 숙이기)

```python
def detect_lean_forward(prev_nose_z, cur_nose_z, move_th=0.02):
    if prev_nose_z is None:
        return False
    dz = prev_nose_z - cur_nose_z  # z 감소 → 카메라와 거리 감소
    return dz > move_th
```

- 현재 `merge.py`에는 **함수 정의만 존재**하고
  - 실제 인터뷰 세션(`run_interview_session`)에서
  - `detect_lean_forward`가 호출되거나,
  - 세션 요약에 통계로 포함되지는 않습니다.

---

## 7. Normalization & Future Work

### 7.1 현재 구현된 정규화

- **Eye-contact Ratio**
  - Z-Score: `z_eye = (eye_ratio - 0.70) / 0.15`

- **Smile**
  - 위에서 제시한 평균/표준편차(32.93, 17.72)를 사용하면,
  - 필요할 때 `z_smile = (avg_smile_0_100 - 32.93) / 17.72` 형태로 동일한 z-score 정규화를 적용할 수 있습니다.
  - 다만, 이 값은 **면접 맥락이 아닌 유튜브 1인 화자 데이터셋**에 기반하므로 “임시 기준”으로 간주하는 것이 안전합니다.

### 7.2 추후 확장 시 권장 사항

1. **면접 전용 데이터셋 구축**
   - 실제 모의/실제 면접 영상을 여러 세션 수집
   - `eye_contact_ratio`, `avg_smile_0_100`, `nod_count` 등을 로깅
   - 이 데이터셋에서 정식 Mean/Std/Percentile 계산

2. **프레임/세션 로깅 모듈**
   - `/logs` 디렉터리 등에 JSON/CSV로 프레임/세션 피처를 저장
   - 별도 `analyze_logs.py`에서 이들을 집계해 ko-liwc 방식의 정식 FEATURE_STATISTICS.md 생성

---

## 8. References

- Acarturk, C. et al. (2021). *Gaze Aversion in Conversational Settings: An Investigation Based on Mock Job Interview.*  
- Esmer, B. (2022). *An Experimental Investigation of Gaze Behavior Modeling in VR.* MSc Thesis.  
- Ye, X. et al. *Low-cost Geometry-based Eye Gaze Detection using Facial Landmarks Generated through Deep Learning.*  
- Naim, I, Tanveer, M. I., Gildea, D., & Hoque, M. E. (2018). *Automated Analysis and Prediction of Job Interview Performance.* IEEE Transactions on Affective Computing.  
- Pennebaker, J. W., Booth, R. J., Boyd, R. L., & Francis, M. E. (2015). *Linguistic Inquiry and Word Count: LIWC2015.* (텍스트 기반 ko-liwc 모듈과 연계 시 참고)

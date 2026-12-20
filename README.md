# 촬영 조건에 따른 3D 운동 동작 분류

MediaPipe에서 추출한 33개 관절의 3차원 좌표로 ArmRaise(팔 들기), JumpingJacks(점핑잭), Squat(스쿼트)를 구분한다. 정면 영상만 학습한 MLP와 선명한 대각선 영상도 학습한 MLP를 비교하고, 정면 검증 영상에서 시간축 CNN과 관절별 움직임의 영향을 분석했다.

## 1. 실행 환경과 설치

Windows, Miniforge, Python 3.10, CPU 환경을 기준으로 한다. 아래 명령은 압축을 푼 저장소 최상위 폴더에서 Windows용 Miniforge Prompt(CMD)로 실행한다. 처음 두 줄은 새 환경을 만드는 경우에 사용한다.

```bat
conda create -n motion_repro python=3.10 -y
conda activate motion_repro
python -m pip install -r requirements.txt
```

## 2. 제출된 모델로 바로 평가하기

키포인트와 가중치가 들어 있어 원본 영상 없이 다음 명령으로 두 MLP의 영상별 예측을 확인할 수 있다. **기록한 결과를 확인하려면 재학습 전에 실행한다.**

```bat
python scripts/p4_compare_models.py
```

출력 파일은 `results/independent_test_comparison.csv`다. 각 구간의 Softmax 확률을 동작별로 평균한 뒤 가장 높은 동작을 하나 선택한다.

| 실제 동작 | 정면 학습 MLP | 대각선 추가 MLP |
|---|---|---|
| ArmRaise | ArmRaise | ArmRaise |
| JumpingJacks | ArmRaise | ArmRaise |
| Squat | ArmRaise | Squat |
| 맞힌 영상 수 | 1/3 | 2/3 |

서로 다른 Test 영상은 동작당 한 편이다. 대각선 영상을 추가하면서 촬영 각도와 데이터 양이 함께 바뀌었다. 한 편의 개선을 다른 사람이나 환경에서의 성능으로 일반화하기 어렵다.

## 3. 데이터와 전처리

- `data/raw_keypoints/<동작>/<동작>_01.npz`부터 `_05.npz`까지 총 15개다. 01~03은 정면 기본 학습, 04는 공통 검증, 05는 대각선 추가 학습에 쓴다.
- `data/test_keypoints/<동작>/<동작>_Test.npz` 3개는 어둡고 하반신이 잘린 대각선 영상에서 추출했다. 학습과 검증에서 제외했다.
- `data/dataset/labels.json`에서 ArmRaise는 0, JumpingJacks는 1, Squat는 2다. `split_manifest.json`에는 해당 학습 조건의 원본별 분할과 구간 수가 들어 있다.
- `checkpoints/`에는 두 MLP와 두 CNN의 가중치가 있다. `scripts/`의 높이 보정 코드가 `utils/viser_test.py`를 불러온다.
- 영상을 먼저 나눈다. p2에서 p1_2의 높이 보정 함수를 불러와 프레임별로 더 낮은 발끝 높이를 뺀다. 30프레임씩 15프레임 간격으로 잘라 입력을 만든다. 구간당 크기는 30 × 99이고 인접 구간이 절반씩 겹친다.

## 4. 저장된 모델로 검증과 실패 분석 재현하기

다음 두 p2 명령은 각각 `data/experiments/baseline/`과 `data/experiments/augmented/`를 만들며 작업용 `data/dataset/`은 마지막 조건으로 갱신한다. 모델 가중치는 바꾸지 않는다.

```bat
python scripts/p2_build_fixed_split.py --mode baseline
python scripts/p2_build_fixed_split.py --mode augmented
python scripts/p4_compare_validation_models.py
python scripts/p5_motion_diagnostics.py
python scripts/p6_window_failure_diagnostics.py
python scripts/p7_temporal_feature_ablation.py
```

학습 구간은 정면 237개, 대각선 추가 311개다. 정면 검증 84구간에서 기본 MLP, 추가 MLP, 기본 CNN은 각각 83개, 추가 CNN은 82개를 맞혔다. 원래 입력에서 네 모델 모두 검증 영상 3개를 맞혔다. CNN과 관절 고정 실험은 정면 검증 영상에서 비교했다. p5와 p6에서 기존 Test를 다시 살펴본 결과는 실패 분석에만 사용했다.

## 5. 모델 재학습

재학습은 **별도 복사본**에서 한다. 아래 명령은 해당 복사본의 가중치를 교체한다. MLP는 검증 정확도가 가장 높은 가중치를 같은 이름으로 저장하므로 다음 학습 전에 조건별로 복사한다. 공통 설정은 Adam, 학습률 0.001, 배치 크기 16, 30 epoch, 시드 42다.

```bat
python scripts/p2_build_fixed_split.py --mode baseline
python scripts/p3_train_mlp.py
copy /Y checkpoints\best_mlp.pth checkpoints\baseline_mlp.pth
python scripts/p2_build_fixed_split.py --mode augmented
python scripts/p3_train_mlp.py
copy /Y checkpoints\best_mlp.pth checkpoints\augmented_mlp.pth
python scripts/p3_train_temporal_cnn.py --dataset baseline
python scripts/p3_train_temporal_cnn.py --dataset augmented
python scripts/p4_compare_validation_models.py
python scripts/p4_compare_models.py
```

## 6. 데모 실행

공개 저장소에서는 2절의 명령으로 영상별 예측을 확인할 수 있다. 영상과 함께 추론 화면을 보려면 동일한 키포인트에 대응하는 원본 3편을 로컬 `data/raw_videos/`에 둔다. 파일명은 `ArmRaise_Test.mp4`, `JumpingJacks_Test.mp4`, `Squat_Test.mp4`다. 원본과 녹화본은 저장소에서 제외했다.

```bat
python scripts/p9_live_inference_screen_demo.py --check
python scripts/p9_live_inference_screen_demo.py
```

첫 명령은 파일과 MLP 로딩을 확인한다. 두 번째 명령은 영상을 재생하면서 저장된 좌표로 구간별 추론을 실행한다. 첫 30프레임 이후 15프레임마다 최근 구간 예측과 누적 평균 확률을 갱신한다. 같은 영상 3편을 기본 MLP와 대각선 추가 MLP로 각각 시연한다. Esc로 종료한다.

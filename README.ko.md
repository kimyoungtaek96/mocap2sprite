# mocap2sprite

[English](README.md)

걷기·달리기 모션캡처 파일(BVH, ASF/AMC)을 반복되는 2D 옆모습 포즈로 바꿔 줍니다. 스프라이트를 그릴 때 밑그림으로 쓸 PNG, 한 줄로 이은 시트, GIF, 관절 좌표 JSON이 나옵니다.

![8프레임 걷기, 일반 비율과 3등신](docs/strip.png)

파일에서 깨끗한 한 주기를 찾아 오른쪽을 보게 돌리고, 앞으로 가는 이동은 빼되 위아래 흔들림은 남긴 뒤, 처음과 끝을 이어 원하는 프레임 수로 뽑습니다.

## 설치와 첫 실행

Python 3.10 이상이 필요합니다. 데이터가 없어도 예제로 바로 해 볼 수 있습니다.

```
git clone https://github.com/kimyoungtaek96/mocap2sprite
cd mocap2sprite
pip install .
python examples/make_walk.py walk.bvh
mocap2sprite convert walk.bvh -o walk.json --frames 8 --fps 10 --render out
```

`out/preview.gif`를 열어 보세요.

## 사용법

```
# 3등신 6프레임 달리기, 64픽셀
mocap2sprite convert run.bvh -o run.json --name run --frames 6 --fps 12 --heads 3 --render run --size 64

# CMU 방식(ASF + AMC)
mocap2sprite convert 35_01.amc --skeleton 35.asf -o walk.json --render walk

# ControlNet용 OpenPose 색
mocap2sprite render walk.json -o control --style openpose --size 512
```

- `--frames`: 한 주기의 프레임 수. 생략하면 원래 속도를 유지합니다.
- `--heads`: 등신 변경. 팔다리 각도는 그대로입니다.
- `--slice A:B`: 원본의 이 구간에서만 주기를 찾습니다.
- `--in-place`: 제자리에서 걷는 파일용입니다.
- `--map`: 관절 이름을 못 알아볼 때 직접 지정합니다. `mocap2sprite joints 파일.bvh`로 인식 결과를 볼 수 있습니다.

변환하면 발이 미끄러지지 않으려면 캐릭터를 초당 몇 픽셀 움직여야 하는지도 알려 줍니다.

밝은 팔다리가 가까운 쪽(캐릭터의 오른쪽), 어두운 팔다리가 먼 쪽입니다.

## 한계

- 0.1 버전입니다. 손으로 계산한 좌표와 가상 뼈대로 검증했고, **실제 모션캡처 파일로는 아직 폭넓게 시험하지 않았습니다.**
- 거의 직선으로 걷거나 달리는 동작만 됩니다. 대기, 점프, 공격은 안 됩니다.
- Y축이 위인 파일만 됩니다.
- 눈, 코, 귀, 뒤꿈치 위치는 추정값입니다.

모션 데이터는 들어 있지 않습니다. 사용하는 자료의 라이선스를 확인하세요. 변환해도 원본의 조건은 그대로입니다.

[MIT 라이선스](LICENSE)

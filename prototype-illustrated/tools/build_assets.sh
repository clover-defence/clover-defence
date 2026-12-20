#!/usr/bin/env bash
# 시안(reference/mockup-v3.png)에서 게임 에셋(board.jpg, spr/*.png)을 다시 뽑는다.
# 필요: python3, numpy, scipy, pillow, opencv-contrib-python (cv2.xphoto)
set -e
cd "$(dirname "$0")"
mkdir -p work && cd work
cp ../*.py .
python3 - <<'PY'
import cv2
im=cv2.imread('../../../reference/mockup-v3.png')
cv2.imwrite('board_orig.png',im[80:979,0:800])   # 왼쪽 전장 영역 (800x899)
PY
python3 cut.py          # 오른쪽 패널 캐릭터 마스크 -> masks.pkl (전장쪽 grabcut은 실패해서 사용 안 함)
python3 clean_board.py  # 전장에서 유닛 제거: xphoto SHIFTMAP 인페인팅 -> board_shift.png (약 20초)
python3 fix_board.py    # 깨끗한 중앙 플랫폼을 템플릿으로 복제해 잔상 덮기 + 길 패치 -> board_final.jpg
python3 sprites.py      # 캐릭터 11종 PNG(RGBA) -> spr/
cp board_final.jpg ../../board.jpg
cp spr/*.png ../../spr/
echo "done"

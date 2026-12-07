"""저장소 맨 위 폴더에서 입력 생성, 분석 및 검증을 한 번에 재현한다.

    python src/run_all.py

1. 단위 시험
2. 합성 시험 자료 생성(시드가 고정되어 있어 저장소의 data/synthetic, data/truth와 같은 파일이 다시 만들어진다)
3. 합성 실험: 개발용 6개로 보류 임계값 확인, 최종 12개로 성공 기준 판정
4. 실측 사진 실험: 클램퍼 출력 사진 3장
5. 경계 조건 실험: 잘린 파형의 오판독 검사(개발용·발견용 기존 원본과, 별도 R·C 조합의 독립 검증용)
결과는 results/ 폴더에 다시 쓰인다(summary_final.md, lab_summary.md, boundary_holdout.md 등).
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
STEPS = (
    ("단위 시험", [PYTHON, "-m", "unittest", "discover", "-s", "src/tests", "-t", "src"]),
    ("합성 시험 자료 생성", [PYTHON, "src/make_dataset.py"]),
    ("합성 실험(개발용 6개)", [PYTHON, "src/run_experiments.py", "--set", "dev"]),
    ("합성 실험(최종 12개)", [PYTHON, "src/run_experiments.py", "--set", "final"]),
    ("실측 사진 실험(3장)", [PYTHON, "src/run_lab.py"]),
    ("경계 조건 실험(개발·발견·독립 검증)", [PYTHON, "src/run_boundary.py"]),
)


def main() -> None:
    # 출력을 파일로 돌려도 τ, µ 같은 글자가 깨지지 않도록 하위 프로세스는 UTF-8로 출력한다
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    started = time.perf_counter()
    for number, (name, command) in enumerate(STEPS, start=1):
        print(f"\n[{number}/{len(STEPS)}] {name}: python {' '.join(command[1:])}", flush=True)
        step_started = time.perf_counter()
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        print(f"  → {time.perf_counter() - step_started:.0f}초", flush=True)
    minutes = (time.perf_counter() - started) / 60
    print(f"\n완료({minutes:.1f}분): results/summary_final.md, results/lab_summary.md, "
          "results/boundary_holdout.md를 확인하세요.")


if __name__ == "__main__":
    main()

"""실험별 실행 명령에서 공통으로 사용하는 결과 경로."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
SUMMARIES = RESULTS / "summaries"
TABLES = RESULTS / "tables"
LAB = RESULTS / "lab"

# README 6.1~6.3절의 대표 그래프. 04·05는 직접 촬영한 실행 화면이다.
JITTER_PLOT = RESULTS / "01_추정법별_오차_비교.png"
LAB_PLOT = RESULTS / "02_실측_시정수와_기준_범위.png"
BOUNDARY_PLOT = RESULTS / "03_판독_규칙_개선_전후.png"


def prepare_directories() -> None:
    for folder in (FIGURES, SUMMARIES, TABLES, LAB):
        folder.mkdir(parents=True, exist_ok=True)

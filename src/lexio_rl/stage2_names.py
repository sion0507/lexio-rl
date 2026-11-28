"""2단계 이름 상수: belief 수준, 결과 파일, belief 출처, 옵션 (D-99~D-102, D-106~D-108).

학습기(torch)와 합치기(torch 없음)가 같은 이름을 쓰도록 한곳에 모은다.
이 모듈은 아무것도 불러오지 않으므로 torch가 없는 CI에서도 합치기가 쓸 수 있다.
"""

# [trainer_options] 이름
BELIEF_OPTION = "belief_level"
ORACLE_REFERENCE_OPTION = "oracle_reference"
SELFPLAY_DEALS_OPTION = "belief_selfplay_deals"

# belief_level 값 (D-99). 1단계 설정은 none
NONE = "none"
B1 = "b1"
B2 = "b2"
B3 = "b3"            # 스펙 6 (#61)
ORACLE = "oracle"
BELIEF_LEVELS = (NONE, B1, B2, B3, ORACLE)

# S2-B0는 belief_level이 아니라 이 학습기로 정함 (D-107)
B0_PROBE_TRAINER = "b0_probe"

# 표에 쓰는 수준 이름
LEVEL_B0 = "B0"
LEVEL_LABELS = {B1: "B1", B2: "B2", B3: "B3", ORACLE: "Oracle"}
LEVELS = (LEVEL_B0, LEVEL_LABELS[B1], LEVEL_LABELS[B2], LEVEL_LABELS[B3], LEVEL_LABELS[ORACLE])

# 최종 평가 훅이 결과 폴더에 더 쓰는 파일 (D-100~D-102, D-107)
PHASE_FILE = "phase.csv"
BELIEF_FILE = "belief.csv"
PROBE_FILE = "probe.csv"           # S2-B0: belief.csv와 같은 열, 출처 b0_probe
RESULT_FILES = {
    LEVEL_B0: (PHASE_FILE, PROBE_FILE),
    LEVEL_LABELS[B1]: (PHASE_FILE, BELIEF_FILE),
    LEVEL_LABELS[B2]: (PHASE_FILE, BELIEF_FILE),
    LEVEL_LABELS[B3]: (PHASE_FILE, BELIEF_FILE),
    LEVEL_LABELS[ORACLE]: (PHASE_FILE,),
}

# 결과 파일의 열. 합치기가 평가 하네스 없이 열을 검사하도록 여기에 둠 (phase.py·belief_metrics.py가 씀)
PHASE_FILE_COLUMNS = (
    "agent", "opponent", "min_opponent_tiles", "situation", "has_one_or_two",
    "decisions", "pass_rate", "one_two_rate", "one_two_legal_decisions", "one_two_when_legal_rate",
    "oracle_agreement",
)
BELIEF_FILE_COLUMNS = (   # belief.csv, probe.csv
    "agent", "context", "source", "min_opponent_tiles", "situation", "has_one_or_two",
    "decisions", "tile_log_likelihood", "count_error",
)

# belief.csv·probe.csv의 출처 (D-102, D-107)
B0_PROBE_SOURCE = "b0_probe"
B1_BASELINE_SOURCE = "b1_baseline"
B2_CLASSIFIER_SOURCE = "b2_classifier"
B3_VAE_SOURCE = "b3_vae"           # VAE 샘플 빈도 (03 8절)
# 국면 표의 칸별 belief 정확도에 쓰는 그 수준 자신의 출처 (D-108)
OWN_SOURCE = {LEVEL_B0: B0_PROBE_SOURCE, LEVEL_LABELS[B1]: B1_BASELINE_SOURCE,
              LEVEL_LABELS[B2]: B2_CLASSIFIER_SOURCE, LEVEL_LABELS[B3]: B3_VAE_SOURCE}


def level_of(trainer: str | None, options: dict | None) -> str | None:
    """설정의 학습기·[trainer_options]로 정한 2단계 수준 이름 (B0·B1·B2·Oracle). 1단계면 None."""
    if trainer == B0_PROBE_TRAINER:
        return LEVEL_B0
    return LEVEL_LABELS.get((options or {}).get(BELIEF_OPTION, NONE))

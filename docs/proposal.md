# 불완전 정보 게임 렉시오에서의 강화학습: 학습 방법 비교와 상대 패 추론을 통한 성능 향상

---

### 1. 연구 배경 및 목적

**① 비대칭(불완전)정보 게임과 강화 학습**

바둑·체스처럼 모든 정보가 공개된 게임과 달리, 포커·마작·카드게임은 상대의 패가 보이지 않는 **불완전정보게임**임. 이런 게임에서는 두 가지 어려움이 생김.

- 같은 관측이라도 상대 패에 따라 최선의 수가 달라지므로, 에이전트 입장에서 상태를 완전히 알 수 없음.
- 내 행동이 정보를 흘리므로, 항상 같은 수를 두는 정책은 상대에게 읽혀 손해를 봄.

**② 렉시오**

렉시오는 3~5명이 각자 패를 숨긴 채, 앞사람보다 높은 조합을 내거나 패스하면서 먼저 패를 모두 털어내는 게임임. 라운드가 끝나면 남은 `2` 한 장마다 손패 전체 장수를 두 배로 세고, **배수 적용 후 장수 차이만큼 점수를 주고받음** (D-58).

- 타일: 해·달·별·구름 4가지 무늬 × 숫자 1~15, 총 60개
- 인원별 사용 타일: 3인 1~9(36개, 1인 12개), 4인 1~13(52개, 1인 13개), 5인 1~15(60개, 1인 12개)
- 서열: 3 < 4 < … < 15 < 1 < 2, 같은 숫자는 구름 < 별 < 달 < 해
- 조합: 싱글, 페어, 트리플, 5장 조합(스트레이트 < 플러시 < 풀하우스 < 포카드+1 < 스트레이트 플러시)
- 앞사람과 같은 장수의 더 높은 조합만 낼 수 있고, 나머지가 모두 패스하면 마지막으로 낸 사람이 새로 시작함

렉시오에서 이기려면 **상대가 무엇을 들고 있는지 추론하는 능력**이 중요함. 2는 가장 높은 숫자라 선을 잡는 데 유용하지만, 아껴 두는 사이 상대가 먼저 패를 털면 남은 2 한 장마다 정산에서 손패 전체 장수가 두 배가 됨 (D-58). 따라서 2를 아껴둘지 지금 써서 선을 잡을지는 "상대가 곧 패를 다 털 것인가"와 "상대가 더 높은 패를 가졌는가"에 달려 있고, 이 판단에 상대 패 추론이 직접 쓰임. 패스는 당장 보상이 없지만 상대의 높은 패를 소모시키는 수단이 됨.

**③ 연구 질문**

최근 연구는 "평범한 PPO가 불완전정보게임에서 의외로 강하다"는 결과를 보고함.

- **Big 2 (Patwa, ICML 2026 Workshop):** 렉시오와 거의 같은 4인 카드게임에서, 같은 조건이면 PPO가 MC Q·SARSA·Q-learning보다 높은 승률을 보임. 단, 시드 1개, 학습 32만 판의 소규모 실험임.
- **Reevaluating Policy Gradient Methods (Rudolph et al., ICLR 2026):** 2인 불완전정보게임 5종에서 튜닝된 PPO류가 CFR·PSRO·NFSP 기반 방법보다 낮은 착취가능도를 보임. 핵심 요인은 기본값보다 큰 엔트로피 계수(0.05~0.2)였음.

반면 투이도우디주에서는 MC 기반 DouZero와 PPO 기반 PerfectDou가 모두 좋은 결과를 내, 어느 쪽이 나은지는 정리되지 않았음. 또한 Big 2 논문은 **상대 모델링(belief)과 탐색은 비교하지 않았다**고 스스로 한계로 밝힘.

이에 본 프로젝트는 다음 두 질문에 답하고자 함.

- **Q1.** 렉시오에서 같은 조건(신경망, 학습량, 튜닝 기회)으로 학습하면 PPO, MC Q, SARSA, Q-learning 중 어느 방법이 가장 좋은가? Big 2의 결론이 다중 시드와 공정한 튜닝 아래에서도 유지되는가?
- **Q2.** 가장 좋은 방법에 상대 패 추론을 단계적으로 붙이면 성능이 얼마나 오르는가? 어떤 형태의 추론(규칙 기반 필터, 분류 모델, 생성모델, 생성모델 기반 수읽기)이 가장 큰 기여를 하는가?

**④ 가설**

- **H1:** 같은 조건에서 PPO가 가장 높은 평균 점수를 낼 것임. Big 2와 Rudolph et al.의 결과가 렉시오에서도 유지된다고 보기 때문임. 다만 DouZero는 MC 방식이 actor-critic보다 안정적이었다고 보고했으므로, 학습량이 길어지면 MC Q가 따라잡을 가능성도 함께 확인함.
- **H2:** belief 단계(B0 → B3)를 쌓을수록 평균 점수가 오르고 Oracle과의 격차가 줄어들 것임. 상대가 "곧 패를 털 것인가"를 판단하는 데 필요한 정보가 단계마다 늘어나기 때문임.
- **H3:** 생성모델의 기여는 입력에 붙일 때(B3)보다 수읽기에 쓸 때(B4) 더 크게 나타날 것임. 샘플의 평균은 분류 모델의 예측과 비슷해지지만, 수읽기는 샘플 하나하나의 구체적인 패 배치를 쓰기 때문임.

---

### 2. 선행연구

**① 클라이밍 카드게임**

**Charlesworth, "Application of Self-Play RL to a Four-Player Game of Imperfect Information," 2018** [원문 미확인 · Big 2 2026 본문의 서술 기준]

- Big 2에 PPO 자기대국을 처음 적용함. 412비트 상태 벡터와 1,695개 고정 행동 출력에 마스킹을 거는 구조를 썼음. Big 2 2026 논문은 이 구조 대신 합법 행동별 점수기를 써서 차별화함.

**Zha et al., "DouZero," ICML 2021** [원문 미확인]

- **방법:** 3인 비대칭 역할 카드게임 투이도우디주에서, 판 종료 점수로 Q(s,a)를 학습하는 Deep Monte Carlo(DMC)와 행동을 카드 행렬로 인코딩하는 방식을 제안함. 상대 패는 추론하지 않고 지금까지의 기록만 입력으로 씀.
- **결과:** 기존 투이도우디주 AI들을 능가했다고 보고함. 저자들은 actor-critic 변형이 잘 학습되지 않았고, DMC를 TD 방식으로 바꿔도 이점이 없었다고 서술함.

**Zhao et al., "DouZero+," 2022** [원문 미확인]

- **방법:** DouZero에 다음 차례 상대의 패를 예측하는 신경망을 붙여 실제 패로 지도학습하고, 예측값을 Q 네트워크 입력에 붙임. 코치 네트워크로 학습용 판을 고르는 방법도 더함.
- **결과:** DouZero보다 승률이 올랐다고 보고함. 예측 정확도 자체나 예측이 바꾼 판단은 보고하지 않음.

**Yang et al., "PerfectDou," NeurIPS 2022** [원문 미확인]

- **방법:** PPO 기반으로, 학습할 때만 critic에 모든 플레이어의 패를 보여 주고 실제 정책은 공개 정보만 쓰는 "완전정보 증류"를 제안함. 보상 설계도 추가함.
- **결과:** DouZero보다 높은 성능을 보고함. 같은 게임에서 MC 기반(DouZero)과 PPO 기반(PerfectDou)이 모두 강한 결과를 낸 셈이어서, 어느 학습 방식이 나은지는 정리되지 않았음.

**Zhang et al., "AP-MCTS," IJCAI 2021 · Lei & Lei, "AlphaDou," 2024** [초록 확인]

- AP-MCTS는 공개 정보 위에 AlphaZero식 트리 탐색을 만들고, 상대 패를 샘플링하지 않고 **상대 행동을 직접 예측**함. 초록에서 정확한 행동 예측이 성능의 핵심이라고 밝힘.
- AlphaDou는 DMC를 수정해 승률과 기대 점수를 함께 추정하고, 입찰 단계까지 포함한 end-to-end AI를 만듦. 탐색이나 상대 패 샘플링은 쓰지 않음.

**② 정책 경사와 자기대국**

**Rudolph et al., "Reevaluating Policy Gradient Methods for Imperfect-Information Games," ICLR 2026** [본문 확인]

- **질문:** "평범한 정책 경사(PPO 등)는 불완전정보게임에서 잘 안 되므로 게임이론 기반 방법(CFR, PSRO 등)을 써야 한다"는 통념이 맞는가?
- **방법:** NFSP(가상 자기대국), PSRO(더블 오라클), ESCHER(CFR 기반), R-NaD(DeepNash 방식), PPO·PPG·MMD(정책 경사)의 7가지를 같은 신경망(512 × 3층)으로 비교함. 게임은 2인 제로섬 5종(라이어스 다이스, 다크 헥스 2종, 팬텀 틱택토 2종)이고, 정보 상태 수는 600만~2,700만 개임. 방법·게임마다 하이퍼파라미터 50개 × 시드 3개로 튜닝한 뒤, 상위 5개 설정을 새 시드 10개로 다시 돌림. 총 7,000회, CPU 34만 5천 시간이 들었음. 착취가능도는 새로 만든 도구로 근사 없이 정확히 계산함.
- **결과:** PPO·PPG·MMD가 가장 낮은 착취가능도를 보였고, 서로 비슷했음. ESCHER는 모든 게임에서 경쟁력이 없었고, PSRO도 대부분 그랬음. 직접 대결에서 MMD는 NFSP·ESCHER·PSRO를 모든 게임에서 이김(예: 다크 헥스에서 각각 +0.23, +0.52, +0.29). 성능을 가른 핵심 요인은 엔트로피 계수였고, 0.05~0.2에서 가장 좋았음. 이는 주요 라이브러리 기본값(0~0.01)보다 훨씬 큼.
- **한계(저자 명시):** 게임이 5종뿐이고 모두 2인 게임임. 가족마다 대표 방법을 하나씩만 시험함. 1,000만 스텝 이후에도 모든 방법이 계속 개선되고 있었음.

**Heinrich & Silver, "NFSP," 2016** [초록 확인]

- 최선 응답(DQN)과 평균 정책(지도학습)을 함께 학습하는 가상 자기대국을 신경망으로 구현함. 리밋 텍사스 홀덤에서 추상화 없이 근사 내쉬균형에 접근했다고 보고함.

**Perolat et al., "DeepNash," Science 2022** [원문 미확인]

- 상대 말의 정체가 숨겨진 보드게임 Stratego에서, 정규화된 내쉬 동역학(R-NaD) 기반 모델프리 RL로 온라인 플랫폼 상위권 인간 수준에 도달했다고 보고함.

**③ 강화학습 + 탐색**

**Brown & Sandholm, "Libratus"(Science 2018) · "Pluribus"(Science 2019)** [원문 미확인]

- 포커에서 미리 계산한 청사진 전략에, 실전 중 남은 부분만 다시 푸는 하위게임 해결을 결합함. Libratus는 1대1 노리밋 홀덤에서, Pluribus는 **6인** 노리밋 홀덤에서 프로 선수들을 이겼다고 보고함. Pluribus는 다인원 게임에서도 이 접근이 통한다는 것을 보여 준 사례임.

**Brown et al., "ReBeL," NeurIPS 2020** [초록 확인]

- "공개 정보 + 각 플레이어 패에 대한 확률 분포"를 하나의 상태(공개 belief 상태)로 보고, AlphaZero처럼 자기대국 RL과 탐색을 결합함. 2인 제로섬에서 내쉬균형 수렴을 보이고, 헤즈업 노리밋 홀덤에서 인간 최상위 수준을 보고함.

**Sokota et al., "Ataraxos," 2025** [초록 확인]

- 자기대국 RL과 테스트 시점 탐색을 결합해 Stratego 역대 최다 우승자를 큰 차이로 이김. 같은 기법으로 Barrage Stratego 초인간, Hanabi와 투이도우디주 최고 성능을 주장하며, 기존 연구보다 자릿수가 다르게 적은 연산을 썼다고 밝힘.

**Straka, Lisý, Schmid, "Superhuman AI for Generals.io," 2026** [초록 확인]

- 숨은 정보가 강한 실시간 전략게임에서, 승/패 희소 보상만 쓰는 정책 경사 + ViT로 H200 4장 × 4일 학습함. 5,000명 이상의 1대1 래더에서 1위에 올랐고, 상위 2명과의 대결 성적은 199승 70패였음.

**④ 상대 패 추론(belief)과 숨은 정보 샘플링**

**Li et al., "Suphx," 2020 (마작)** [원문 미확인]

- 학습 초기에는 숨은 정보(상대 패)를 보여 주고 점점 가리는 oracle guiding, 최종 순위를 예측하는 전역 보상 예측 등을 써서 온라인 마작 플랫폼에서 최상위 인간 수준을 보고함.

**Hanabi 연구 (Bard et al. 2020; BAD 2019; SPARTA 2020)** [원문 미확인]

- 협력 카드게임 Hanabi는 자기 패만 보이지 않으므로, 동료 행동으로 자기 패를 추론해야 함. BAD는 공개 belief를 명시적으로 유지하고, SPARTA는 **belief에서 가능한 패를 샘플링해 각 행동을 시뮬레이션**한 뒤 가장 좋은 행동을 고르는 테스트 시점 탐색으로 기존 정책을 개선함. Hanabi는 패 조합이 적어 belief를 정확히 계산할 수 있지만, 렉시오는 그렇지 않아 학습된 모델이 필요함.

**Rebstock et al., "Policy Based Inference in Trick-Taking Card Games," 2019 (Skat)** [초록 확인]

- 카드게임 AI의 고전 기법인 PIMC(상대 패를 여러 번 나눠 보고 각각을 완전정보 게임처럼 풀어 평균)를 쓸 때, 상대 행동 모델로 "어떤 패 배치가 더 그럴듯한지" 확률을 추정함. 이전 추론 방법보다 추론이 좋아졌고, Skat AI의 성능도 올랐다고 보고함. 생성모델은 쓰지 않음.

**Rebstock et al., "GO-MCTS," 2024** [초록 확인]

- 실제 상태 대신 관측 기록 위에서 MCTS를 하고, 다음 관측을 생성하는 트랜스포머를 자기대국으로 학습함. Hearts·Skat·The Crew에서 시험함.

**선행연구와의 차이**

- 클라이밍 카드게임의 기존 탐색 연구는 상대 패를 **뽑지 않거나**(AP-MCTS), 탐색 없이 학습만 함(DouZero, PerfectDou, AlphaDou). 트릭테이킹 게임(Skat)의 PIMC 연구는 상대 행동 모델로 샘플링하지만 VAE 같은 생성모델은 쓰지 않음.
- 조사 범위에서 **렉시오에 RL을 적용한 공개 연구는 찾지 못했음.**

---

### 3. 방법

**① 렉시오 환경 구현**

- Python으로 규칙 엔진을 직접 구현함(조합 판정, 합법 행동 생성, 점수 정산). 인원(3·4·5인)은 설정값으로 받음.
- 학습 단위는 1라운드, 보상은 라운드 종료 시 배수를 반영한 정산 점수를 정규화한 값임(중간 보상 0). 계산은 D-58과 [환경 스펙 4절](spec/02-environment.md#4-보상)을 따름.
- 관측: 내 패, 현재 바닥 조합, 지금까지 나온 타일, 상대별로 낸 타일, 상대별 남은 장수, 패스 횟수, 인원 수. Big 2 논문의 277차원 관측을 렉시오 타일 수(최대 60)에 맞게 바꾼 형태임.
- 상대 패는 관측에 넣지 않음. 시뮬레이터는 실제 패를 알고 있으므로 belief 모델의 학습 정답으로 사용함.
- 기본 실험은 **3인 고정**으로 하고, 인원 일반화는 확장 실험으로 둠.

**② 공통 신경망 구조**

- 상태 인코더: 내 패를 타일 임베딩 + self-attention으로 요약하고, 나머지 공개 정보를 작은 MLP로 인코딩해 합침.
- 행동 점수기: 매 턴 합법 행동을 전부 나열하고, 각 행동의 특징을 MLP로 인코딩한 뒤 상태 임베딩과 내적해 점수를 냄. PPO에서는 이 점수를 logit으로, 가치 기반에서는 Q(s,a)로 씀.
- 낼 수 없는 수는 후보에 없으므로 별도의 마스킹이 필요 없음.
- **네 방법 모두 같은 인코더·점수기·크기**를 사용함.

**③ 1단계: 학습 방법 비교**

| 방법 | 학습 신호 | 비고 |
| --- | --- | --- |
| PPO | GAE advantage, clip, 엔트로피 보너스 | 별도 가치 헤드 |
| MC Q | 라운드 최종 점수(몬테카를로 리턴) | ε-greedy 탐색 |
| SARSA | r + γQ(s′, a′) | 타깃 네트워크 |
| Q-learning | r + γ max Q(s′, a) | 타깃 네트워크 |

- **시간 단위:** 한 에이전트 입장에서 s′는 **내 다음 차례의 관측**으로 둠(그 사이 상대들의 차례는 환경의 일부로 봄). 내 다음 차례가 오기 전에 라운드가 끝나면 최종 점수를 목표값으로 씀. 보상이 라운드 끝에 한 번만 오고 라운드가 짧으므로 γ = 1로 둠.
- **다중 시드:** 방법당 시드 3개 이상, 95% 신뢰구간 보고.
- **공정한 튜닝:** 모든 방법에 같은 수(5개)의 하이퍼파라미터 설정을 줌. PPO는 엔트로피 계수 {0, 0.01, 0.05, 0.1, 0.2}, 가치 기반은 ε 감소 일정·학습률 조합 5개를 탐색함. 시드 1개로 고르면 설정 선택이 우연에 좌우될 수 있으므로, 본 학습의 1/4 길이로 **시드 2개씩** 돌려 평균이 가장 좋은 설정을 고름.
- **같은 보상 크기:** 모든 방법에 같은 보상 정규화를 적용함(Big 2는 가치 기반만 13으로 나눔).
- **같은 학습량:** 같은 판 수와 같은 신경망 크기. 학습 곡선을 함께 보고해 "짧은 학습에서는 PPO, 긴 학습에서는 MC가 따라잡는가"도 확인함.
- **자기대국:** 기본은 현재 정책 자기대국(한 정책이 세 자리를 모두 맡음). Big 2에서 가장 좋았던 방식임.

**④ 2단계: 상대 패 추론 단계적 추가 (belief ablation)**

1단계에서 가장 좋았던 방법(이하 **기본 정책**)에 상대 패 추론을 한 단계씩 더함. 각 단계는 **이전 단계의 입력을 모두 유지한 채** 하나만 더한 것이므로(B1 ⊂ B2 ⊂ B3), 단계별 성능 차이가 그 요소의 기여도가 됨.

| 단계 | 이름 | 추가되는 것 | 참고 연구 |
| --- | --- | --- | --- |
| B0 | 추론 없음 | 기본 정책 그대로 | DouZero, Big 2 |
| B1 | 규칙 기반 필터 | 공개 정보만으로 확실히 알 수 있는 사실(남은 타일 집합, 상대가 특정 조합에 패스했다면 그보다 높은 조합이 없을 가능성 등)을 계산해 입력에 붙임 | 사람의 카드 세기 |
| B2 | 분류 모델 | B1 + 타일마다 어느 상대가 가졌는지 예측하는 신경망을 실제 패로 지도학습하고, 예측 확률과 여기서 계산한 상대별·숫자별 기대 장수를 입력에 붙임 | DouZero+ |
| B3 | VAE 생성모델 | B2 + 조건부 VAE로 상대 패 배치를 여러 개 샘플링해 만든 **조합 단위 특징**을 입력에 붙임. 남은 장수·나온 타일과 모순되는 샘플은 버림 | 본 프로젝트 |
| B4 | 상상 대국 수읽기 | B3의 샘플 K개 각각에서 상위 후보 수(+패스)를 2~3턴 진행해 보고, 상대 패를 보고 학습한 **oracle 가치망**으로 채점한 뒤 평균이 가장 높은 수를 고름. 샘플들이 서로 비슷하면(확신이 높으면) 수읽기를 생략함 | PIMC, SPARTA, ReBeL / 본 프로젝트 |
| (상한) | Oracle | B0 입력 + 실제 상대 패 (실전 불가) | 비교 기준 |

- **B3의 조합 단위 특징:** 샘플 평균(숫자별 보유 장수)은 B2의 분류 확률과 거의 같은 정보이므로, 샘플을 그대로 요약하면 생성모델의 장점이 사라짐. 그래서 샘플마다 "상대가 현재 바닥보다 높은 싱글·페어·트리플·5장 조합을 낼 수 있는가", "2·1을 들고 있는가"를 계산해 그 비율(확률)을 상대별로 붙임. 이는 타일 간 상관관계가 반영된 값이라 숫자별 독립 예측인 분류 모델로는 얻을 수 없음. 샘플 평균·분산도 함께 붙임.
- **B4의 수읽기 진행:** 샘플 하나를 실제 상태로 놓고, 수읽기 안에서는 나와 상대 모두 학습된 B3 정책으로 수를 둠. 2~3턴 뒤 상태는 oracle 가치망으로 채점함.
- B1~B3은 학습 단계의 입력을 바꾸므로, 단계마다 기본 정책을 다시 학습함.
- B4는 학습된 B3 정책 위에 **평가 시에만** 수읽기를 얹으므로 추가 학습 비용이 거의 없음. oracle 가치망만 따로 학습함.
- B4의 비교 실험: VAE 샘플 대신 남은 장수만 맞춰 무작위로 타일을 나눠 주는 고전 PIMC와 비교해 **생성모델 belief의 기여**를 분리함.

---

### 4. 평가

**① 평가 상대**

- **Random:** 합법 행동 중 무작위
- **Greedy(공격형):** 낼 수 있으면 항상 가장 낮은 조합
- **Smart(보수형):** 높은 패(1, 2)를 아끼고, 페어·5장 조합을 깨지 않으며, 바로 이길 수 있으면 이기는 규칙 기반 봇
- **교차 대전:** 서로 다른 방법·단계의 에이전트끼리 한 테이블에서 대전

**② 지표**

| 지표 | 내용 |
| --- | --- |
| 평균 점수 | 라운드당 평균 획득 점수 (렉시오 점수 규칙) |
| 승률(1등 비율) | 가장 먼저 패를 턴 비율. 3인 무작위 기준선 33.3% |
| belief 정확도 | 상대별·숫자별 보유 장수 예측 오차, 실제 패의 로그우도 (B2, B3) |
| 패스 판단 품질 | 같은 상태에서 Oracle 에이전트의 선택과의 일치율 |
| 착취 테스트 | 학습된 에이전트 두 자리를 고정하고, 남은 한 자리에 새 에이전트를 짧게 학습시켜 빼앗기는 점수 (근사 최선응답) |
| 계산 비용 | 학습 시간, 한 수당 결정 시간 (특히 B4) |

**③ 통계**

- 시드 3개 이상, 평가 라운드는 상대별 10,000판 이상, 좌석은 매 판 무작위
- 95% 신뢰구간 표시, 단계 간 차이는 시드 간 짝지은 비교로 검정

**④ 해석상 한계**

- **패스 판단 품질의 기준:** Oracle 에이전트도 학습된 정책이지 최적 정책이 아님. 따라서 "Oracle과의 일치율"은 판단 품질의 근사치로만 해석함.
- **B4의 한계:** 샘플마다 상대 패를 안다고 가정하고 채점하므로, 실제로는 구분할 수 없는 상황들에 서로 다른 수를 고르는 것처럼 평가되는 PIMC의 고질적 문제(strategy fusion)가 남음. 수읽기 깊이를 2~3턴으로 짧게 두는 것도 이 영향을 줄이기 위함임.
- **3인 고정:** 기본 실험 결과가 4·5인에도 그대로 성립한다고 보장할 수 없음. 인원 일반화는 확장 실험에서 따로 확인함.

---

### 5. 차별화 및 연구 의의

1. **렉시오에서의 최초 RL 연구:** 조사 범위에서 렉시오에 RL을 적용한 공개 연구는 찾지 못했음. 규칙 엔진과 학습 환경 자체가 산출물이 됨.
2. **Big 2 결과의 검증:** 시드 1개, 한쪽만 튜닝, 보상 크기 차이라는 Big 2 논문의 한계를 보완해 "PPO가 가치 기반보다 낫다"는 결론이 공정한 조건에서도 유지되는지 확인함.
3. **belief의 단계별 기여 분석:** 기존 연구(DouZero+, PerfectDou, Suphx)는 상대 정보 활용 방식 하나만 제안하고 최종 승률을 보고함. 본 프로젝트는 규칙 필터 → 분류 → 생성 → 수읽기를 같은 조건에서 한 단계씩 쌓아 **각 요소가 얼마나 기여하는지** 보여 줌.
4. **생성모델 기반 수읽기:** 클라이밍 카드게임에서 학습된 생성모델(VAE)로 상대 패를 샘플링해 짧은 수읽기에 쓰고, 불확실할 때만 수읽기를 하는 구성은 기존 연구에서 찾지 못함.

---

### 6. 구현 계획 및 계산 환경

- **언어·프레임워크:** Python, PyTorch
- **참고 코드:** DouZero(병렬 actor·DMC), CleanRL(PPO), Big 2 논문의 행동 점수기 구조
- **학습 장비:** 단일 GPU PC 1~2대. 조합당 학습 시간은 첫 학습 실험으로 측정한 뒤 확정함

**실험 수 (전부 수행 시)**

| 단계 | 조합 | 시드 | 학습 횟수 |
| --- | --- | --- | --- |
| 1단계 튜닝 | 4방법 × 설정 5개 (본 학습의 1/4 길이) | 2 | 40 (본 학습 환산 10) |
| 1단계 본 실험 | 4방법 × 최적 설정 | 3 | 12 |
| 2단계 B1~B3 + Oracle | 4조건 (B0는 1단계 결과 재사용) | 3 | 12 |
| 2단계 B4 | 평가만 (oracle 가치망 학습 1회, PIMC 비교 포함) | 3 | 1 + 평가 |

**우선순위와 축소 계획**

계산 시간이 부족하면 아래 순서로 진행하고, 뒤쪽 항목부터 줄임.

| 우선순위 | 범위 | 비고 |
| --- | --- | --- |
| 필수 | 1단계 전체, 2단계 B0·B1·B2·Oracle | Q1과 Q2의 핵심 답 |
| 권장 | B3 (VAE) | H3의 절반 |
| 선택 | B4 수읽기, 인원 일반화 | 시간이 남으면 수행 |

**위험 요소와 대비책**

- **규칙 엔진:** 5장 조합의 합법 행동 생성이 가장 까다로움. 1인 패가 12~13장이라 5장 조합 후보는 최대 1,287개로 계산 가능한 수준임. 규칙 엔진은 단위 테스트로 먼저 검증함.
- **VAE 학습 실패:** 생성모델이 잘 학습되지 않으면 B3를 생략하고, B4는 B2 분류 모델의 확률로 패를 샘플링해 진행함. 이 경우에도 "샘플링 수읽기가 도움이 되는가"라는 질문은 유지됨.
- **학습 규모:** DouZero는 GPU 4장으로 30일 동안 학습했지만, 이는 최고 수준 성능을 위한 것임. 본 프로젝트는 방법·단계 간 **상대적 차이**를 보는 것이 목적이므로 학습량을 같은 수준으로 맞추는 것이 더 중요함.

---

### 7. 기대 결과물

- 렉시오 규칙 엔진과 RL 학습 환경(공개 가능)
- 4가지 학습 방법의 공정 비교표와 학습 곡선 (다중 시드, 신뢰구간)
- belief 단계별 ablation 표와 belief 정확도 그래프
- 상상 대국 수읽기의 성능·계산 비용 분석
- 패스 판단 분석과 착취 테스트 결과

---

### 참고문헌

**클라이밍 카드게임·직접 비교 대상**

- Patwa, "Self-Play Reinforcement Learning under Imperfect Information in Big 2," ICML 2026 Workshop. https://arxiv.org/abs/2605.28863
- Charlesworth, "Application of Self-Play Reinforcement Learning to a Four-Player Game of Imperfect Information," 2018. https://arxiv.org/abs/1808.10442
- Zha et al., "DouZero: Mastering DouDizhu with Self-Play Deep Reinforcement Learning," ICML 2021. https://arxiv.org/abs/2106.06135
- Zhao et al., "DouZero+: Improving DouDizhu AI by Opponent Modeling and Coach-guided Learning," 2022. https://arxiv.org/abs/2204.02558
- Yang et al., "PerfectDou: Dominating DouDizhu with Perfect Information Distillation," NeurIPS 2022. https://arxiv.org/abs/2203.16406
- Zhang et al., "Combining Tree Search and Action Prediction for State-of-the-Art Performance in DouDiZhu," IJCAI 2021. https://www.ijcai.org/proceedings/2021/470
- Lei & Lei, "AlphaDou: High-Performance End-to-End Doudizhu AI Integrating Bidding," 2024. https://arxiv.org/abs/2407.10279

**정책 경사·자기대국**

- Rudolph et al., "Reevaluating Policy Gradient Methods for Imperfect-Information Games," ICLR 2026. https://www.mit.edu/~gfarina/2026/iclr26_reevaluating
- Schulman et al., "Proximal Policy Optimization Algorithms," 2017. https://arxiv.org/abs/1707.06347
- Heinrich & Silver, "Deep Reinforcement Learning from Self-Play in Imperfect-Information Games," 2016. https://arxiv.org/abs/1603.01121
- Perolat et al., "Mastering the Game of Stratego with Model-Free Multiagent Reinforcement Learning," Science 2022. https://arxiv.org/abs/2206.15378
- Straka, Lisý, Schmid, "Superhuman AI for Generals.io," 2026. (링크 추가 필요)

**belief·탐색**

- Li et al., "Suphx: Mastering Mahjong with Deep Reinforcement Learning," 2020. https://arxiv.org/abs/2003.13590
- Bard et al., "The Hanabi Challenge: A New Frontier for AI Research," Artificial Intelligence 2020. https://arxiv.org/abs/1902.00506
- Foerster et al., "Bayesian Action Decoder for Deep Multi-Agent Reinforcement Learning" (BAD), ICML 2019. https://arxiv.org/abs/1811.01458
- Lerer et al., "Improving Policies via Search in Cooperative Partially Observable Games" (SPARTA), AAAI 2020. https://arxiv.org/abs/1912.02318
- Brown et al., "Combining Deep Reinforcement Learning and Search for Imperfect-Information Games" (ReBeL), NeurIPS 2020. https://arxiv.org/abs/2007.13544
- Rebstock et al., "Policy Based Inference in Trick-Taking Card Games," 2019. https://arxiv.org/abs/1905.10911
- Rebstock et al., "Transformer Based Planning in the Observation Space with Applications to Trick Taking Card Games," 2024. https://arxiv.org/abs/2404.13150
- Sokota et al., "Scalable Decision Making for Games of Imperfect Information" (Ataraxos), 2025. https://arxiv.org/abs/2511.07312
- Brown & Sandholm, "Superhuman AI for Heads-Up No-Limit Poker: Libratus Beats Top Professionals," Science 2018. https://www.science.org/doi/10.1126/science.aao1733
- Brown & Sandholm, "Superhuman AI for Multiplayer Poker," Science 2019. https://www.science.org/doi/10.1126/science.aay2400

**생성모델**

- Kingma & Welling, "Auto-Encoding Variational Bayes," 2013. https://arxiv.org/abs/1312.6114

**게임 규칙**

- 렉시오 규칙: 만두게임즈 공식 페이지 https://www.didanonia.com/lexio , 위키백과 https://ko.wikipedia.org/wiki/렉시오

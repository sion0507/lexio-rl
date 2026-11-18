# RL/AI on climbing (shedding) card and tile games, and where Lexio sits

Notes compiled 2026-11-18. "Verified" means the primary page (arXiv abstract/HTML, thesis PDF, or ICML virtual page) was opened during this research. "Snippet only" means the claim comes from a search-result summary or a secondary citation and was not checked against the full text.

## Q1. What RL work exists on DouDizhu, Big 2, GuanDan, Tichu, President/Daifugo and related games, and how is it set up?

### Takeaway
The climbing-game RL literature is concentrated on three games: DouDizhu (3 players, 1 vs 2 teams, bidding), GuanDan (4 players, 2 vs 2) and Big 2 (4 players, free-for-all). Each paper usually proposes one system (most often DouZero-style Deep Monte Carlo, DMC) and reports win rates against baselines. Fair multi-algorithm comparisons are rare and small: Patwa 2026 (Big 2, single seed, no stated tuning protocol), a Tichu bachelor thesis (DQN vs PPO) and Chef's Hat (DQL/A2C/PPO). Opponent-hand inference appears as a single bolt-on module (DouZero+, Chen & Lu 2024, Big 2 DMC variants), never as a staged ablation.

### Cited Findings

**Per-game summary table** (sources in the bullets below)

| Game | Players / teams | Bidding / exchange | Reward used in RL | Main methods | Opponent-hand inference? | Fair multi-algorithm comparison? |
|---|---|---|---|---|---|---|
| DouDizhu | 3; Landlord vs 2 Peasants (asymmetric team) | Bidding (DouZero trains without it) | WP (+1/-1) or ADP (score) | DMC (DouZero), DMC+opponent model (DouZero+), PPO + perfect-info distillation (PerfectDou), MCTS + action prediction (AP-MCTS), DMC + bidding (AlphaDou) | DouZero+ (opponent model); Chen & Lu 2024 | Only internal ablations (DMC vs SARSA vs actor-critic in DouZero) |
| Big 2 | 4; free-for-all | None | Terminal score: winner gets sum of losers' remaining cards | PPO (Charlesworth 2018); PPO vs MC-Q vs SARSA vs Q-learning (Patwa 2026); DMC + opponent model (Chen & Lu 2024, Luo & Tan 2024) | Chen & Lu 2022/2024, Luo & Tan 2024 | Patwa 2026 (single seed, no tuning protocol) |
| GuanDan | 4; 2 vs 2, level progression across rounds, tribute | Tribute between rounds | Level advancement by finishing order | DMC (DanZero), PPO with pretraining (DanZero+), GuanZero, SDMC, GS2 subgame solving (OpenGuanDan) | Not as hand prediction; GS2 learns to narrow opponent info sets | No controlled family comparison (OpenGuanDan states agents differ in several factors) |
| Tichu | 4; 2 vs 2 | Card passing, Tichu / Grand Tichu bets | Team point difference per round | DQN vs PPO, with/without behaviour cloning (thesis); PPO + imitation (Müller 2020, per thesis) | No | Thesis-level DQN vs PPO |
| Chef's Hat (President-like) | 4; free-for-all with roles | Role-based card exchange | Winning = most often Chef | DQL vs A2C vs PPO | No | Yes, hyperopt-tuned, but small budget and unclear equal tuning |
| Daihinmin / Daifugo | Typically 5 in UEC competition (not verified) | Rank-based card exchange | Expected rank (IPSJ paper, snippet only) | Value learning by self-play, rule/MC players, hand-estimation methods | Yes: hand-estimation line of work (Japanese) | No |

**DouDizhu**
- DouZero (Zha et al., ICML 2021) uses Deep Monte Carlo with card-matrix action encoding and parallel actors. It was "Trained from scratch in a single server with only 48 cores and four 1080Ti GPUs" for 30 days and "ranked the first in the Botzone leaderboard among 344 AI agents" — [DouZero (ar5iv)](https://ar5iv.labs.arxiv.org/html/2106.06135) (verified)
- DouZero puts the action space at 27,472 actions and says it "can not be easily abstracted." Players "need to reason about both competing and cooperation over a huge action space" — [DouZero](https://ar5iv.labs.arxiv.org/html/2106.06135) (verified)
- DouZero on other algorithm families: "previous work shows that DQN and A3C can not make satisfactory progress in DouDizhu"; on its own actor-critic variant, "we observe the Actor-Critic fails"; and "policy gradient methods, such as A3C, cannot leverage the action features in DouDizhu" — [DouZero](https://ar5iv.labs.arxiv.org/html/2106.06135) (verified)
- DouZero on TD vs MC: "we do not observe a clear benefit of using TD learning"; "DMC learns slightly faster than SARSA in wall-clock time and sample efficiency"; DQN "is very unstable and often diverges in DouDizhu" — [DouZero](https://ar5iv.labs.arxiv.org/html/2106.06135) (verified)
- DouZero does no opponent-hand inference. Its input includes the union of the other two players' hands (the unseen card set), and it cites DeltaDou as using "Bayesian methods to infer hidden information." It is "trained on randomly generated decks without the bidding network"; a supervised bidding network is added only at evaluation — [DouZero](https://ar5iv.labs.arxiv.org/html/2106.06135) (verified)
- DouZero rewards: WP uses "+1 or -1 reward to the final timestep"; ADP uses the score directly. ADP-trained agents are more cautious with bombs — [DouZero](https://ar5iv.labs.arxiv.org/html/2106.06135) (verified)
- DouZero+ (Zhao et al., arXiv 2022, no peer-reviewed venue listed) adds opponent modeling and a "coach network" to DouZero. It reports it "ranks top in the Botzone leaderboard among more than 400 AI agents." The abstract gives no ablation separating the opponent model from the coach — [DouZero+ arXiv](https://arxiv.org/abs/2204.02558) (abstract verified)
- PerfectDou (Yang et al., NeurIPS 2022) uses actor-critic with PPO + GAE and a "perfect-training-imperfect-execution" framework (global information guides training, and the policy plays imperfect-information at test time). It claims to beat all existing DouDizhu AIs — [PerfectDou arXiv](https://arxiv.org/abs/2203.16406) (abstract verified)
- AP-MCTS (IJCAI 2021) and AlphaDou (2024) are cited in the team's proposal. I did not re-verify them here — [proposal refs: IJCAI 2021/470](https://www.ijcai.org/proceedings/2021/470), [AlphaDou arXiv](https://arxiv.org/abs/2407.10279)
- OpenSpiel includes Dou Dizhu (3 players, marked "lightly tested") — [OpenSpiel games list](https://openspiel.readthedocs.io/en/latest/games.html) (verified)

**Big 2**
- Charlesworth (arXiv 2018) trained PPO purely by self-play on four-player Big 2 (13 cards each, 1–5-card combos) with no tree search. The trained agent "outperforms amateur human players after only a relatively short amount of training time" — [Charlesworth arXiv](https://arxiv.org/abs/1808.10442) (abstract verified)
- Patwa, "Self-Play Reinforcement Learning under Imperfect Information in Big 2," arXiv:2605.28863 (v1 21 May 2026, v2 28 Jun 2026), University of Pennsylvania. **Venue confirmed:** a poster at the ICML 2026 Workshop "New Frontiers in Game-Theoretic Learning," not the main conference — [ICML virtual page](https://icml.cc/virtual/2026/78739); [arXiv abs](https://arxiv.org/abs/2605.28863) (both verified)
- Patwa setup: 4 players, free-for-all. Reward is the terminal score only: the winner gets the sum of the losers' remaining cards, and each loser gets minus their own count. Value-based methods divide rewards by 13 (no division stated for PPO). Training is 5,000 batches × 64 games, about 320k games per agent, 7–13 h on a 6-core laptop i7. Each result uses **one** training/evaluation seed. No hyperparameter-tuning procedure is given, nor whether tuning effort was equal. All methods share one architecture: self-attention hand encoder, 80-dim action features through an MLP, and a dot-product scorer over legal actions. The observation has 277 dims — [Patwa HTML v2](https://arxiv.org/html/2605.28863v2) (verified)
- Patwa results (win rate, avg score) at the final checkpoint, 1,000 games per opponent:
  - PPO (β=0): 85.4% / 58.2% / 37.1% vs Random / Greedy / Smart
  - MC-Q: 80.5 / 50.2 / 32.5
  - SARSA: 81.0 / 44.2 / 30.6
  - Q-learning: 79.2 / 49.8 / 27.3
  - PPO with entropy β=0.05 is best at 90.1 / 64.8 / 43.5.
  - Current-policy self-play beats checkpoint self-play and Smart-only training.
  - There is an internal inconsistency: the Table 3 MC-Q row matches the β=0 Table 1 values despite the text saying β=0.05.
  
  Source: [Patwa HTML v2](https://arxiv.org/html/2605.28863v2) (verified)
- Patwa's stated limitations: single seed, no variance reported, no CFR/Deep CFR comparison, and no search-augmented or opponent-modeling agents. The paper "does not explicitly model beliefs over hidden hands." Suggested future work: whether value methods close the gap with longer training, and cross-play — [Patwa HTML v2](https://arxiv.org/html/2605.28863v2) (verified)
- Patwa's related work cites DouZero (MC value approximation "highly effective") as contrasting with its finding. It also cites Chen & Lu (2022, 2025) on multi-opponent prediction and an MDP decomposition for Big 2, and Luo & Tan (2024) on Big 2 DMC with opponent modeling, action filtering and longer training. GuanDan and other climbing games are not discussed — [Patwa HTML v2](https://arxiv.org/html/2605.28863v2) (verified)
- Chen & Lu, "Improved learning efficiency of deep Monte-Carlo for complex imperfect-information card games," *Applied Soft Computing* 2024. It adds an Opponent Model that predicts hidden information, plus Optimized DMC (ODMC) using Minimum Combination Search to filter suboptimal actions, with ablations on both DouDizhu and Big 2 — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1568494624003193) (snippet only; the page returned 403)
- Chen & Lu, IEEE Access 2022, "Challenging AI with Multi-Opponent and Multi-Movement Prediction for the Card Game Big2," uses MCTS/ISMCTS-based prediction of multiple opponents' moves — [ResearchGate](https://www.researchgate.net/publication/359927024_Challenging_Artificial_Intelligence_with_Multi-Opponent_and_Multi-Movement_Prediction_for_the_Card_Game_Big2) (snippet only)
- An MDP-based Big2 AI "with Card-Playing Strategy and Free-Playing Right Exploration" exists (Chen & Lu, per Patwa's citation) — [ResearchGate](https://www.researchgate.net/publication/382093419_Markov_Decision_Process_Based_Artificial_Intelligence_with_Card-Playing_Strategy_and_Free-Playing_Right_Exploration_for_Four-Player_Card_Game_Big2) (snippet only)
- A search snippet attributes a Big 2 DMC preprint to Luo, Zha, Zhang and Tan. It gives Big2 as ~10^28 states and 19,899 legal actions vs DouDizhu's ~10^83 states and 27,472 actions, and notes a survey with a different Big2 figure (10^85) — [preprint PDF (host unreachable)](https://d197for5662m48.cloudfront.net/documents/publicationstatus/310518/preprint_pdf/520d00dd51fe803e9160dcdef423de5d.pdf) (snippet only; figures uncertain)
- GitHub nseluga/big-two-ai was described in search results as "DouZero-style DMC engine, pre-registered strength ladder, cross-play benchmark, belief-search study." The repo returned 404 when fetched (deleted or private), so its results could not be checked — [GitHub (404)](https://github.com/nseluga/big-two-ai) (unverified)

**GuanDan**
- DanZero (arXiv 2210.17087, 2022) uses DMC with distributed actors and a learner. It trained 30 days on 160 CPUs + 1 GPU and beat 8 heuristic-rule baselines — [DanZero (ar5iv)](https://ar5iv.labs.arxiv.org/html/2210.17087); [DeepAI summary](https://deepai.org/publication/danzero-mastering-guandan-game-with-reinforcement-learning) (snippet-level)
- DanZero+ (Zhao, Lu, Zhao, Zhou, Li; arXiv Dec 2023, no peer-reviewed venue listed) adds a policy-based RL algorithm on top of DMC. "The huge action space" significantly affects policy-based algorithms, so a pre-trained model is needed to make training workable. The policy-based version is reported superior — [DanZero+ arXiv](https://arxiv.org/abs/2312.02561) (abstract verified; the abstract does not name PPO, though secondary summaries do)
- GuanZero (Yanggong, Pan, Wang; arXiv Feb 2024) uses Monte-Carlo methods plus a neural encoding scheme to "regulate behavior" — [arXiv 2402.13582](https://arxiv.org/abs/2402.13582) (abstract verified)
- OpenGuanDan (Li et al., arXiv 2602.00676, Jan 2026) has these features:
  - Game: 4 players in 2 vs 2 teams, two 54-card decks, level progression and tribute, wild level cards. Legal actions "up to 10^4"; information sets up to 10^36 vs 10^23 for DouDizhu.
  - Benchmarked agents: GS2 (subgame solving), SDMC and DanZero (both DMC). PPO is not benchmarked.
  - Head-to-head: GS2 beats SDMC 56.7% and DanZero 62.0%.
  - Vs humans: no agent exceeds 50% (GS2 42.5%).
  - It recommends DMC and advises against explicit best-response opponent modeling.
  
  Source: [OpenGuanDan HTML](https://arxiv.org/html/2602.00676v1) (verified)

**Tichu**
- Wyss, "Reinforcement Learning for Tichu: A Comparison of Deep Q-Networks and Proximal Policy Optimization," BSc thesis, University of Bern, 2024 (year inferred from citation access dates):
  - Game: 4 players in 2 vs 2 teams, 56 cards, Tichu / Grand Tichu bets, card trading.
  - Reward: team point difference per round.
  - Simplifications: straight bombs removed (action space ~10^9 → ~10^3) and 1,415 masked actions.
  - Training: 150M steps, with opponent sampling (80% latest, 20% older).
  - Result: "PPO, especially when combined with BC, outperforms DQN." Only PPO+BC beat the rule agent. BC "significantly enhances agent performance."
  - Earlier work: Müller (2020), PPO + imitation for Tichu.
  
  Source: [Wyss thesis PDF](https://prg.inf.unibe.ch/wp-content/uploads/2024/08/BA_NicolasWyss.pdf) (verified)
- Castelein, "Determinization for Monte Carlo Tree Search in the Card Game Tichu" (Leiden BSc), uses search on Mini-Tichu — [LIACS thesis](https://theses.liacs.nl/pdf/KoenCastelein.pdf) (snippet only)

**President / Chef's Hat / Daihinmin (Daifugo)**
- Barros, Tanevska, Sciutti, "Learning from Learners" (arXiv 2004.04000, submitted to ICPR 2020):
  - Game: Chef's Hat, 4 players, a shedding game with roles (Chef/Sous-Chef/Waiter/Dishwasher) and role-based card exchange. The winner is the player who is Chef most often.
  - Setup: DQL vs A2C vs PPO, tuned with TPE/Hyperopt against random agents, 1,000 training games plus 50 self-play generations × 1,000 games.
  - Result: PPO is best overall, but DQL slightly beat PPO in the generation-50 self-play test (42.9 vs 40.3).
  - No opponent modeling.
  
  Source: [Chef's Hat HTML](https://arxiv.org/html/2004.04000v1) (verified)
- Pagat calls Daifugo/Daihinmin close kin of Big Two, Zheng Shangyou, Tien Len, President and The Great Dalmuti, and notes an early Dai Hinmin was the direct ancestor of President — [Pagat Daifugo](https://pagat.com/climbing/daifugo.html) (snippet only)
- An IPSJ Game Informatics paper describes RL of state value (expected rank) in Daihinmin via self-play from random players, reaching near the strength of UEC competition winners — [IPSJ-GI18039007](https://ipsj.ixsq.nii.ac.jp/record/186105/files/IPSJ-GI18039007.pdf) (snippet only; Japanese)
- Nakayama (Kochi University of Technology thesis, ~2024), "A Study on DAIHINMIN Players That Dynamically Switch Opponent-Hand-Estimation Methods," states: "In DAIHINMIN … it has been shown that the accuracy of the opponents' hand estimation positively affects a player's strength." It switches among 5 estimation methods (including a cheating/oracle one) with a bandit — [Kochi Tech thesis PDF](https://www.kochi-tech.ac.jp/library/ron/pdf/2024/03/20/1275108.pdf) (English abstract verified)

**Benchmarks / toolkits**
- OpenSpiel: Dou Dizhu is the only climbing game. There is no Big 2, Tichu, President, GuanDan or Daifugo — [OpenSpiel games](https://openspiel.readthedocs.io/en/latest/games.html) (verified)
- Pgx: no climbing games. It has Bridge bidding, Kuhn/Leduc poker and Sparrow Mahjong among card/tile games — [Pgx GitHub](https://github.com/sotetsuk/pgx) (verified)
- RLCard: Dou Dizhu is the only climbing game (alongside Blackjack, Leduc, Texas Hold'em, UNO, Mahjong, etc.) — [RLCard (ar5iv)](https://ar5iv.labs.arxiv.org/abs/1910.04376) (snippet only)

### Inferences
- No paper runs a *fair, multi-seed, equal-tuning* comparison of policy-gradient vs MC vs TD value methods in any climbing game:
  - Patwa: 1 seed, no tuning protocol, value-only reward scaling.
  - Wyss and Chef's Hat: student/small-scale, with confounds (BC, few games).
  - DouZero: in-house ablation with an actor-critic that the authors say lacked action features.
  
  So Q1 of the team's study is a real gap, not a re-run.
- In climbing games, opponent-hand inference so far appears in two forms: a single module bolted onto a DMC learner (DouZero+, Chen & Lu 2024, Luo & Tan 2024 per citation), or classical search/estimation in Daihinmin. No work found stacks rule filter → classifier → generative sampler → sampling-based lookahead with an oracle upper bound in one game under fixed conditions.
- Lexio-specific toolkits do not exist in the major benchmarks (OpenSpiel/RLCard/Pgx). A Lexio environment would be a new benchmark artefact.

### Gaps
- Full texts of DouZero+, Chen & Lu 2024 and Luo & Tan 2024 were not read, so the size of the opponent-model gain and the ablation details are unverified.
- PerfectDou's quantitative gain over DouZero and its compute were not verified in this pass.
- The Daihinmin/UEC literature is mostly in Japanese. Player counts, methods and the original source for "hand-estimation accuracy correlates with strength" (cited inside the Nakayama thesis) were not traced.
- No RL papers were found specifically for Pusoy Dos, Tien Len, Winner (Hong Kong), Zheng Shangyou, or The Great Dalmuti. These games were not searched exhaustively.
- The nseluga/big-two-ai "belief-search study" could not be inspected (404).

## Q2. Is there any published or preprint AI/RL work on Lexio?

### Takeaway
No academic AI/RL work on Lexio was found in English or Korean. GitHub has only game implementations (online server/client, a UE5 toy), not learning agents. The claim "first RL study of Lexio" is defensible as "none found in these searches," not as a proven absence.

### Cited Findings
- Web search for "렉시오 강화학습" returned no Lexio-related results (only unrelated RL pages) — [search result example](https://arxiv.org/pdf/2005.14419) (negative result)
- Web search for "Lexio tile game AI reinforcement learning github" returned no Lexio repository — [search result example](https://awesome.ecosyste.ms/projects/github.com%2Falexliap%2Fmultiagent_games) (negative result)
- RISS search for "렉시오": 312 hits (73 domestic papers, 105 theses, 127 books, 7 reports). All previewed items concern Lectio Divina (렉시오 디비나), and none of the previewed items concern the game or AI — [RISS search](https://www.riss.kr/search/Search.do?query=%EB%A0%89%EC%8B%9C%EC%98%A4) (only first-page previews seen)
- KCI-oriented web search found no Lexio AI paper. It found unrelated Korean game-AI papers (e.g., Dixit behaviour prediction, Korea Computer Game Society 2024) and a GameMeca news article on the Lexio board-game launch by 다고이, which describes the game as an improved version of a rule set "enjoyed by over 600 million people" — [GameMeca](https://www.gamemeca.com/view.php?gid=55065) (snippet only)
- GitHub (`gh search repos 렉시오`) turned up Lexio *game implementations* only:
  - DropFL/lexio-online-server (Colyseus), lexio-online-client (Cocos Creator) and lexio-online-shared-logic
  - jimsil261/maple_worlds (MapleStory-themed Lexio)
  - tama1223/third ("UE5 렉시오(Lexio) 3인 MVP")
  - KyunglokPark/games-IDox (description "Lexio")
  
  `gh search repos lexio` otherwise returns unrelated "Lexio" products (RAG UI, legal SaaS, vocabulary apps) — [GitHub search](https://github.com/search?q=%EB%A0%89%EC%8B%9C%EC%98%A4&type=repositories) (results from gh CLI, 2026-11-18)

### Inferences
- The proposal's statement "조사 범위에서 렉시오에 RL을 적용한 공개 연구는 찾지 못했음" is consistent with this search. The existing Lexio engines on GitHub (e.g., DropFL shared logic) may be useful as cross-checks for the team's rule engine, but they are not RL work.

### Gaps
- KCI, DBpia and ScienceON could not be queried directly (JS-rendered or no direct fetch). RISS was only inspected at the first-page preview level, so a buried game-related thesis is possible though unlikely.
- Google Scholar was not queried directly. Korean undergraduate capstone reports or blog posts (e.g., velog/tistory) about a Lexio bot were not exhaustively searched.

## Q3. Which structural features of Lexio differ from the studied games in ways the literature says matter for learning?

### Takeaway
The literature names several structural features as the source of difficulty: action-space size, mixed cooperation/competition (teams), bidding/tribute/exchange phases, long horizons and sparse rewards, and reward shape (WP vs score). Lexio differs from every well-studied climbing game on at least one of them. It is free-for-all with no teams (unlike DouDizhu, GuanDan, Tichu), has variable 3–5 players (all studied games fix the count), uses pairwise tile-difference scoring where non-winners' relative counts matter (unlike Big 2's winner-takes-sum in Patwa), and has no bidding, tribute or exchange (unlike DouDizhu, GuanDan, Tichu, President-family). Its closest studied relative is Big 2.

### Cited Findings
- **Teams / cooperation:**
  - DouZero says Peasants "need to cooperate in fighting against the Landlord" and frames difficulty as "competing and cooperation over a huge action space" — [DouZero](https://ar5iv.labs.arxiv.org/html/2106.06135)
  - OpenGuanDan highlights GuanDan's "four-player mixed cooperation-competition objective, dynamic team composition, long-horizon credit assignment across rounds, and tribute mechanics" — [OpenGuanDan](https://arxiv.org/html/2602.00676v1)
  - Wyss lists "Competitive and Cooperative" and "Multi Agent" (two teams of two) as key RL challenges in Tichu — [Wyss thesis](https://prg.inf.unibe.ch/wp-content/uploads/2024/08/BA_NicolasWyss.pdf)
- **Action space:**
  - DouDizhu has 27,472 actions — [DouZero](https://ar5iv.labs.arxiv.org/html/2106.06135)
  - GuanDan has legal actions "up to 10^4" — [OpenGuanDan](https://arxiv.org/html/2602.00676v1)
  - Big 2 uses 1,695 fixed outputs in Charlesworth's design, per [Patwa](https://arxiv.org/html/2605.28863v2); another source gives 19,899 legal actions (snippet only)
  - Tichu has ~10^9 combos, reduced to 1,415 actions after simplification — [Wyss](https://prg.inf.unibe.ch/wp-content/uploads/2024/08/BA_NicolasWyss.pdf)
  - DanZero+ says GuanDan's "huge action space" hurts policy-based RL and needs pretraining — [DanZero+](https://arxiv.org/abs/2312.02561)
  - DouZero says A3C "cannot leverage the action features" — [DouZero](https://ar5iv.labs.arxiv.org/html/2106.06135)
- **Bidding / pre-play phases:**
  - DouZero trains without bidding and adds it only at evaluation — [DouZero](https://ar5iv.labs.arxiv.org/html/2106.06135)
  - Tichu has bets and card trading, listed as distinct strategic phases — [Wyss](https://prg.inf.unibe.ch/wp-content/uploads/2024/08/BA_NicolasWyss.pdf)
  - GuanDan tribute creates inter-round dependencies — [OpenGuanDan](https://arxiv.org/html/2602.00676v1)
  - Chef's Hat has role-based card exchange — [Chef's Hat](https://arxiv.org/html/2004.04000v1)
- **Reward shape:**
  - DouZero trained WP (+1/-1) and ADP (score) variants and observed different bomb-use behaviour (ADP agents more cautious) — [DouZero](https://ar5iv.labs.arxiv.org/html/2106.06135)
  - Big 2 in Patwa: winner receives the sum of losers' remaining cards, and each loser gets minus their own count — [Patwa](https://arxiv.org/html/2605.28863v2)
  - Tichu: team point difference — [Wyss](https://prg.inf.unibe.ch/wp-content/uploads/2024/08/BA_NicolasWyss.pdf)
  - Chef's Hat: frequency of being Chef — [Chef's Hat](https://arxiv.org/html/2004.04000v1)
- **Sparse/late reward, episode length:** Tichu rounds last 70–120 turns, with the score revealed only at the end (credit assignment) — [Wyss](https://prg.inf.unibe.ch/wp-content/uploads/2024/08/BA_NicolasWyss.pdf). DouZero sets γ=1 because reward is non-zero only at the last step — [DouZero](https://ar5iv.labs.arxiv.org/html/2106.06135)
- **Player count:**
  - Wyss lists the free-for-all 3-player "Threechu" and the 6-player 3 vs 3 "Tichu Tientsin" as untested future work — [Wyss](https://prg.inf.unibe.ch/wp-content/uploads/2024/08/BA_NicolasWyss.pdf)
  - Rudolph et al. (cited in the team proposal) state their results cover only 2-player games — [proposal ref](https://www.mit.edu/~gfarina/2026/iclr26_reevaluating) (not re-verified here)
- **Lexio rules:**
  - 60 tiles, 4 suits × 1–15. Players 3/4/5 use 1–9 / 1–13 / 1–15, with 12 / 13 / 12 tiles each, so all tiles are always dealt.
  - Combinations: singles, pairs, triples and 5-tile poker hands.
  - Pairwise settlement by the difference in hand counts after doubling the whole hand for each remaining 2. No teams or bidding. [Didanonia's official scoring guide](https://lexio.co.kr/bbs/board.php?bo_table=0107)
  
  Source: [proposal.md, local]; rules sources listed there: [만두게임즈](https://www.didanonia.com/lexio), [Wikipedia ko](https://ko.wikipedia.org/wiki/렉시오)

**Structural comparison (built from the sources above; Lexio column from proposal)**

| Feature | DouDizhu | Big 2 | GuanDan | Tichu | Chef's Hat / President | **Lexio** |
|---|---|---|---|---|---|---|
| Players | 3 fixed | 4 fixed | 4 fixed | 4 fixed | 4 fixed (Chef's Hat) | **3–5 variable; deck size changes with count** |
| Teams | 1 vs 2 asymmetric | none | 2 vs 2 | 2 vs 2 | none | **none** |
| Pre-play phase | bidding | none | tribute | bets + passing | role exchange | **none** |
| Payoff | WP or ADP (with multipliers) | winner takes sum of losers' cards | level advance | team point diff | rank/role | **pairwise differences after applying the multiplier for remaining 2s** |
| Cards per hand | 17 / 20 | 13 | 27 | 14 | varies | **12–13** |
| Action space | 27,472 | ~1.7k–20k | up to 10^4 | ~10^3 (simplified) | small | **singles/pairs/triples + ≤1,287 five-tile combos per hand (proposal)** |

### Inferences
- **Hidden-information structure changes with player count.** In 3-player Lexio (like DouDizhu), all tiles are dealt and you see your own hand plus played tiles. The unseen set splits between exactly two opponents, so a belief over one opponent determines the other. At 4–5 players the split is three- or four-way and combinatorially larger. A classifier/VAE that is adequate at 3p may be inadequate at 5p. No climbing-game paper studies the same game across player counts.
- **Pairwise scoring changes incentives after you can no longer win.** In Big 2 as scored by Patwa, a loser's payoff depends only on its own remaining count. In Lexio, second and third place also settle with each other (per the proposal's description). "Dump tiles even if you can't win" and "keep a specific opponent from emptying" both carry value, which could change the value of passing and of holding 2s. This feature distinguishes Lexio from all reviewed games, but none of the literature tests it directly.
- **The absence of teams and pre-play phases removes confounders.** Lexio isolates the card-play/inference problem better than DouDizhu (bidding + asymmetric team), GuanDan (team + tribute + multi-round levels) or Tichu (bets + passing). This is an argument for Lexio as a cleaner testbed for the specific Q1/Q2 questions, not only as "a new game."
- **The 5-tile poker-hand combinations resemble Big 2** more than DouDizhu (which has chains, airplanes and bombs). This supports reusing Patwa's architecture, and also makes Lexio a natural replication target for Patwa.

### Gaps
- No source directly measures how scoring structure (WP vs pairwise score) affects *which algorithm* wins. DouZero only shows that it changes behaviour (bomb usage).
- No source studies the effect of variable player count in any climbing game.
- Lexio's official scoring details (e.g., extra penalty for remaining 2s) were not verified in this research.

## Q4. Do conclusions (best algorithm, value of hand prediction) change across climbing games? Any evidence that results do not transfer?

### Takeaway
Yes, published conclusions disagree across games. In DouDizhu, DouZero reports actor-critic failing and MC ≥ TD, while PerfectDou later succeeds with PPO. In GuanDan, PPO needs pretraining and DMC is the recommended baseline. In Big 2, Tichu and Chef's Hat, PPO beats value methods (mostly). The disagreement is confounded by architecture (whether action features feed the policy), budget, extra tricks (BC, perfect-info distillation, pretraining) and single seeds, so the literature cannot tell whether the game or the implementation drives the ranking. That is the core justification for a controlled study in a new game.

### Cited Findings
- **DouDizhu, MC/value favoured:** "we observe the Actor-Critic fails"; "we do not observe a clear benefit of using TD learning"; DQN "often diverges" — [DouZero](https://ar5iv.labs.arxiv.org/html/2106.06135)
- **DouDizhu, PPO favoured (with an extra ingredient):** PerfectDou's PPO+GAE with perfect-information distillation claims to beat all existing DouDizhu AIs — [PerfectDou](https://arxiv.org/abs/2203.16406)
- **GuanDan, DMC baseline, PPO needs help:**
  - The policy-based method needs a pre-trained model because of the huge action space — [DanZero+](https://arxiv.org/abs/2312.02561)
  - OpenGuanDan benchmarks only DMC-family and search agents and recommends DMC — [OpenGuanDan](https://arxiv.org/html/2602.00676v1)
- **Big 2, PPO favoured:**
  - PPO > MC-Q > SARSA ≈ Q-learning against Greedy/Smart, single seed — [Patwa](https://arxiv.org/html/2605.28863v2)
  - Patwa explicitly contrasts this with DouZero's MC finding — [Patwa](https://arxiv.org/html/2605.28863v2)
  - Meanwhile Big 2 DMC variants with opponent modeling are reported as strong (Luo & Tan 2024; Chen & Lu 2024) — [Patwa related work](https://arxiv.org/html/2605.28863v2); [Chen & Lu ASoC](https://www.sciencedirect.com/science/article/abs/pii/S1568494624003193) (snippet)
- **Tichu, PPO favoured:**
  - "PPO is better suited for the complex card game Tichu compared to DQN," with BC strongly helping — [Wyss](https://prg.inf.unibe.ch/wp-content/uploads/2024/08/BA_NicolasWyss.pdf)
  - Wyss explicitly raises the transfer question as open: training on other card games "could reveal whether PPO remains the optimal choice across different games or if other RL methods might outperform it in new contexts" — [Wyss](https://prg.inf.unibe.ch/wp-content/uploads/2024/08/BA_NicolasWyss.pdf)
- **Chef's Hat, mixed:** PPO best overall, but DQL slightly ahead in the generation-50 self-play test — [Chef's Hat](https://arxiv.org/html/2004.04000v1)
- **Cross-game transfer (LLMs, not RL):** Wang et al. (NeurIPS 2025) report that, when fine-tuning one model on eight card games, "games with similar rules help each other, while dissimilar-rule games can conflict." A search snippet says GuanDan training helped DouDizhu, while DouDizhu/GuanDan conflicted with the other six games — [arXiv 2509.01328](https://arxiv.org/abs/2509.01328) (abstract verified; game-pair detail snippet only)
- **Hand-estimation value:**
  - Daihinmin: estimation accuracy "positively affects a player's strength," but the best estimator varies, motivating dynamic switching — [Nakayama thesis](https://www.kochi-tech.ac.jp/library/ron/pdf/2024/03/20/1275108.pdf)
  - GuanDan: OpenGuanDan advises against explicit real-time opponent modeling — [OpenGuanDan](https://arxiv.org/html/2602.00676v1)
  - DouDizhu: DouZero+ reports gains with an opponent model but (per abstract) no separated ablation — [DouZero+](https://arxiv.org/abs/2204.02558)

### Inferences
- **Architecture confound:** DouZero attributes actor-critic failure to not using action features. Patwa's PPO, which beat MC-Q, scores each legal action by a feature encoder (dot product). So the DouDizhu-vs-Big 2 disagreement may be partly an action-representation artefact rather than a game property. The team's design (same encoder + action scorer for all four methods) controls for exactly this. It is a concrete, literature-grounded reason the comparison is informative rather than redundant.
- **Answer to "if methods that work elsewhere also work in Lexio, why research it?":** the literature does not establish *which* method works across climbing games. Rankings flip between DouDizhu, GuanDan, Big 2 and Tichu, and every comparison has a confound (single seed, unequal tuning, BC/pretraining/distillation add-ons, different budgets). A controlled replication in a structurally different game is therefore informative in either outcome:
  - If PPO still wins under fair, multi-seed conditions, that is new evidence of robustness.
  - If MC-Q catches up with longer training (as DouZero would predict), that reconciles the DouZero/Patwa conflict.
- **Belief stacking is new:** the value of hand inference is reported both positively (Daihinmin, DouZero+) and sceptically (OpenGuanDan), and never decomposed by inference type. The B0–B4 + oracle ablation addresses an unanswered question rather than replicating a known one.

### Gaps
- No paper was found that runs the *same* algorithm suite across two or more climbing games under one protocol. That is the decisive missing evidence on transfer, and its absence is itself the finding.
- Whether Big 2 opponent-modeling DMC variants (Luo & Tan 2024, Chen & Lu 2024) outperform Patwa's PPO is unknown; they were not compared head-to-head.
- Ataraxos (Sokota et al. 2025, arXiv 2511.07312), cited in the proposal as claiming state of the art in DouDizhu with search, was not re-verified here.

# Opponent-hand inference / belief modeling in imperfect-information game AI: is a stepwise component-wise ablation (B0→B1→B2→B3→B4 + Oracle) new?

Scope note: researched 2026-11-18. Tool budget was limited, so several classic results are marked **[from memory, not re-verified this session]** and should be checked before citing in the proposal. Everything else was read from the abstract or full-text page linked.

## (a) Does explicit belief / hand prediction help RL or search agents, and when did it NOT help?

### Takeaway
Explicit hand prediction has helped in several card games (DouDizhu, Skat, Gin Rummy, Hanabi search), but the gains are role-, game-type- and training-length-dependent and often modest. There are also documented cases where explicit belief was unnecessary (Bridge bidding) or where networks learned opponent-hand information implicitly (Indian Rummy). Better belief accuracy does not reliably turn into better play.

### Cited Findings
- **DouZero+ (DouDizhu).** The opponent model predicts only the *next* player's hand, as a per-rank count distribution (a "multi-head classifier," one head per card rank). It uses an LSTM over move history plus MLPs and is trained with cross-entropy on true hands. A "legal label" (max possible count per rank, derived from own hand and played cards) masks impossible predictions. The output is concatenated with state and action features into the Q-network. — [DouZero+ arXiv HTML](https://arxiv.org/html/2204.02558v1)
- DouZero+ ran a pre-experiment: feeding the next player's *true* hand into the state improved performance, especially for Peasants (an oracle-style upper-bound check). — [DouZero+](https://arxiv.org/html/2204.02558v1)
- DouZero+ opponent modeling gives gains mainly for Peasants. It starts *below* DouZero (the larger input slows learning) and surpasses it only after enough training. For the Landlord, the information helps less when the hand is weak. Combining it with the coach network gives gains that are "not that apparent" at higher performance levels. The paper reports only ADP curves, no prediction accuracy, and no table of WP/ADP vs DouZero. — [DouZero+](https://arxiv.org/html/2204.02558v1)
- **Suphx (Mahjong).** Oracle guiding first trains with perfect features, then removes them via a Bernoulli dropout mask whose keep-probability decays from 1 to 0, then fine-tunes with LR/10. In the offline ablation, ordering is SL < RL-basic < RL-1 (+global reward prediction) < RL-2 (+oracle guiding). The text gives no numeric magnitude for oracle guiding's contribution (box plots only). The 8.74-dan stable rank is from online Tenhou with more training games, so it is not comparable to the ablation. — [Suphx ar5iv](https://ar5iv.labs.arxiv.org/html/2003.13590)
- **Bridge bidding (Gong et al., "Simple is Better," 2019).** Abstract states that "explicitly modeling belief is not necessary in boosting the performance". Their self-play bidding agent outperformed WBridge5. This contrasts with earlier belief-network bidding work (Rong et al.). — [aminer listing](https://aminer.org/pub/5ed9fb219e795e8958fef637/simple-is-better-training-an-end-to-end-contract-bridge-bidding-agent); author list not directly confirmed in fetched results
- **Indian Rummy (IRumAI, arXiv June 2026).** A PPO agent with no belief module; "linear probing reveals that the network implicitly models the opponent's hidden hand from public interactions". A search-result snippet reports probe AUC-ROC 0.744 and top-13 recall 47.2%, beating card counting. The abstract page does not show an explicit belief-module ablation. — [IRumAI arXiv](https://arxiv.org/abs/2606.21975); probe numbers from search snippet of [PDF](https://arxiv.org/pdf/2606.21975), not verified in full text
- **Gin Rummy (AAAI 2021 EAAI track).** A separately trained opponent-hand estimator plugged into a play agent; one paper reports a 61% win rate vs a heuristic agent without hand estimation. — [Opponent Hand Estimation in Gin Rummy](https://ojs.aaai.org/index.php/AAAI/article/view/17838) (search-snippet level)
- **Off-Belief Learning (Hanabi).** An auxiliary task (predict whether each card is playable/discardable/unknown) added to a VDN baseline. In one of two reported settings the AUX variant scores slightly below non-AUX, so auxiliary belief-ish targets are not uniformly helpful. — [OBL arXiv](https://arxiv.org/pdf/2103.04000) (from search summary; table not re-read)
- **PerfectDou.** Uses perfect-training-imperfect-execution (PTIE): global information guides training, and the executed policy uses only imperfect information. The abstract page confirms PTIE but not ablation numbers. — [PerfectDou arXiv](https://arxiv.org/abs/2203.16406)

### Inferences
- The strongest positive evidence for *explicit* belief comes from **search** settings (Skat PIMC, Hanabi SPARTA/LBS; see (c)). For pure model-free RL inputs (DouZero+), gains are real but small, slow to appear, and role-specific.
- Bridge and Indian Rummy are evidence for a null hypothesis the professor may raise: a large enough policy network may learn the belief implicitly, so an explicit belief feature can be redundant. The B0→B1→B2 comparison in the project directly tests this for Lexio. Adding a linear probe of B0's hidden layer (as IRumAI did) would strengthen the interpretation.
- DouZero+'s "true next-hand helps" pre-experiment is the same logic as the project's Oracle row. The project extends it with intermediate rungs and with all opponents rather than only the next player.

### Gaps
- DouZero+ reports no prediction accuracy and no tabulated effect size. PerfectDou's PTIE ablation numbers were not read in full text this session.
- Suphx gives no numeric size for oracle guiding.
- I could not verify "Simple is Better"'s exact belief-network comparison beyond the abstract.

## (b) Generative models (VAE, diffusion, flows, autoregressive/transformer) for sampling hidden information

### Takeaway
Learned *autoregressive* belief models used for sampling in search exist (Hanabi LBS, Belief Fine-Tuning), as does a transformer generative model over observations (GO-MCTS for Hearts/Skat/The Crew). I found **no paper that uses a VAE, diffusion model or normalizing flow to sample opponent hands for card-game search or as RL features**. Climbing/shedding games (DouDizhu, Big 2, Lexio) have no learned-generative-sampler work in the results I found.

### Cited Findings
- **Learned Belief Search (Hu, Lerer, Brown, Foerster 2021).** Replaces exact belief with "an approximate auto-regressive counterfactual belief that is learned as a supervised task". In Hanabi it keeps 55%–91% of the benefit of exact search while cutting compute 35.8×–4.6×. It also scales to 6- and 7-card Hanabi, where exact belief is prohibitively expensive. — [LBS arXiv](https://arxiv.org/abs/2106.09086)
- **Belief Fine-Tuning (Sokota, Hu, Wu, Kolter, Foerster, Brown, ICLR 2022).** Inference-time fine-tuning of a parametric *sequential generative* belief model via approximate dynamic programming. Demonstrated on large Hanabi variants. — [ICLR 2022 poster](https://www.iclr.cc/virtual/2022/poster/6730), [PDF](https://research.facebook.com/file/291538229793451/A-Fine-tuning-Approach-to-Belief-State-Modeling.pdf)
- **GO-MCTS (Rebstock et al. 2024).** MCTS in observation space with a transformer that generates next observations, applied to Hearts, Skat and The Crew. The authors note the generative model can produce impossible histories because it does not know legal observations explicitly. — [arXiv 2404.13150](https://arxiv.org/pdf/2404.13150) (search-snippet level)
- **LeadGenius (Bridge opening leads, Information Sciences 2025).** Neural hand-probability model, then priority-based sampling with filtering, then PIMC. This is a discriminative model used for sampling, not a deep generative model. — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0020025525009302) (abstract snippet only)
- **MAPLE (Li, Guei, Wu, Wu, IEEE CoG 2026).** AlphaZero-style search aggregating evaluations over multiple sampled world states, with a "Siamese-based sampling strategy" to pick informative world states. Beats PIMC-AlphaZero by +291 Elo (Phantom Go) and +136 Elo (Dark Hex). The abstract does not say whether the sampler is compared against uniform. — [arXiv 2605.24139](https://arxiv.org/abs/2605.24139)
- **Fuzzy multiset clustering (MTG-like card games).** Samples hidden cards from learned deck prototypes, giving higher-likelihood determinizations using card co-occurrence. — [ResearchGate](https://www.researchgate.net/publication/343717218_Predicting_Cards_Using_a_Fuzzy_Multiset_Clustering_of_Decks) (snippet level)
- A targeted search for diffusion or normalizing-flow belief models in imperfect-information game search returned no matching paper. The nearest results were belief-state search theory (e.g., update-equivalence ICLR 2024, LAMIR 2025). — [Update-equivalence ICLR 2024](https://www.mit.edu/~gfarina/2024/dtp_iclr24/dtp_iclr24.pdf), [LAMIR arXiv 2510.05048](https://arxiv.org/html/2510.05048v1)

### Inferences
- The project's B3 (conditional VAE producing *joint* hand assignments, used for combination-level features such as "can opponent beat the current pair") has a real conceptual precedent: autoregressive joint beliefs in LBS/BFT, and policy-based inference capturing card correlations in Skat (see (c)). The specific choices (VAE, climbing game, combination-level features for a model-free policy) appear new in the sources I found.
- The reviewer may ask "why VAE rather than autoregressive?" LBS/BFT are the natural baseline. If B3 fails, the project's fallback (sample from the B2 classifier) mirrors CLI in Rebstock 2019, which assumes independence between cards.
- GO-MCTS's "impossible histories" problem matches the project's plan to reject samples that contradict remaining tile counts. Rejection rate should be reported.

### Gaps
- No search confirmed or ruled out VAE use specifically in Bridge/Hearts/Doppelkopf 2020–2026. One extended search found none, but coverage is not exhaustive.
- Whether Ataraxos (Sokota et al. 2025) or DeepNash use any explicit hidden-piece belief model was not checked this session.

## (c) PIMC / determinization with learned belief vs uniform sampling

### Takeaway
In Skat, replacing uniform deals with learned inference inside PIMC gives consistent, statistically significant gains, roughly +4 to +11 tournament points per game. Policy-based inference that captures card correlations beats independent per-card prediction. However, even a cheating "true-state" sampler does not uniformly win, and higher inference accuracy does not always mean better play.

### Cited Findings
- **Solinas, Rebstock, Buro (AAAI 2019), Skat.** A network predicts the location of each of the 32 cards (3 hands + skat), with per-card probabilities multiplied to weight states. Conditions compared: **NI** (no inference = uniform over information set), **KI** (Kermit's table-based, count-driven inference), **BDI** (NN using only bidding/declaration), and **BDCI** (NN + cardplay history). — [ar5iv 1903.09604](https://ar5iv.arxiv.org/html/1903.09604), [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/3909)
  - Points per game at 80/160/320 samples: BDCI vs NI was +9.4/7.6/8.3 (suit), +3.7/3.7/4.0 (grand), +8.9/9.9/10.8 (null). BDCI vs KI was +4.0/3.4/4.7 (suit). KI vs NI was +6.0/4.4/4.6 (suit).
  - "the effect of inference in grands is less noticeable in general". BDCI vs KI and KI vs NI were not significant in grands; the authors attribute this to conservative human bidding.
  - The advantage of learned inference narrows as information sets shrink; methods converge around trick 6.
  - The Oracle there is only an accuracy upper bound (true-state sampling ratio), not a playing agent.
  - Cost: 0.286 s/move (BDCI) vs 0.093 s (KI) at 320 states.
- **Rebstock, Solinas, Buro, Sturtevant (2019), "Policy Based Inference," Skat.** Conditions compared: NI, KI, **CLI** (NN card-location inference assuming independence), **PI** (opponent policy networks estimate reach probability of each sampled world, which captures correlations), and **Cheating Kermit (C)** with all probability on the true state. — [ar5iv 1905.10911](https://ar5iv.labs.arxiv.org/html/1905.10911)
  - Points per game: PI:CLI was 19.50:17.18 (suit), 37.87:37.23 (grand, not significant), 18.84:17.27 (null). NI:CLI was 16.14:24.12 (suit). PI20 is about 5× slower per move than CLI.
  - **Cheating vs CLI:** −3.25 (suit), −8.49 (grand), +9.82 (null). The true-state player *loses* to learned inference in suit and grand games.
  - PI100 has higher accuracy than PI20 but plays worse in null games. The paper says this "contradicts the idea that a higher TSSR value corresponds to better cardplay performance", and the authors call for further study of inference quality in PIMC.
- **SPARTA (Lerer et al., AAAI 2020), Hanabi.** Uses exact belief (enumerable in Hanabi) for single-agent search on top of a blueprint. Per the LBS paper, it was the self-play state of the art when applied to SAD. — [LBS ar5iv](https://ar5iv.org/html/2106.09086), [SPARTA AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/6208/6064). Specific score numbers **[from memory, not re-verified]**.
- **ReBeL (Brown et al. 2020).** Public belief states are tracked exactly by Bayes over enumerable private hands in poker; no learned sampler. — proposal-cited [arXiv 2007.13544](https://arxiv.org/abs/2007.13544) **[abstract-level; not re-read this session]**

### Inferences
- The project's **B4 vs uniform PIMC** comparison is a direct analogue of NI vs BDCI/PI in Skat, so the expected sign of the effect has precedent. What is new is the climbing-game setting, the VAE sampler, an RL-policy rollout with a learned oracle value net instead of a double-dummy solver, and uncertainty-gated search.
- The Cheating-Kermit result warns that an "Oracle" inside a search/evaluation pipeline is not guaranteed to be an upper bound. The project's Oracle is a *policy trained with true hands*, which is different from a cheating PIMC, but the oracle-gap interpretation should still be stated cautiously.

### Gaps
- No PIMC-with-learned-sampler work for climbing/shedding games was found. DouDizhu search work (AP-MCTS) predicts actions rather than sampling hands (per the proposal; not re-checked).
- Long, Sturtevant, Buro, Furtak (AAAI 2010), "Understanding the Success of PIMC," could not be parsed (PDF text extraction failed) — [PDF](https://cdn.aaai.org/ojs/7562/7562-13-11092-1-2-20201228.pdf). From memory **[not re-verified]**, it characterizes PIMC success by leaf correlation, bias and disambiguation factor. That framework would be a natural way to argue where Lexio sits.

## (d) Has any paper decomposed each belief component cumulatively (rule filter → discriminative → generative → search) in one game, with an oracle?

### Takeaway
Not in full. The closest prior work is the Skat PIMC line (Solinas 2019; Rebstock 2019). It compares no inference vs rule/table-based vs NN discriminative vs correlation-aware policy-based inference, plus a cheating true-state player, in one game. However, all of these are **sampling sources for a fixed search procedure** (no RL policy features), trained on human data, with no deep generative model and no search-on/off axis. DouZero+ and Suphx each test one component against no-component.

### Cited Findings
- Partial ladder in Skat. Solinas 2019 covers NI → KI (hand-crafted table inference, roughly a rule filter) → BDI → BDCI (NN), all within PIMC. Rebstock 2019 adds CLI (independent per-card NN) → PI (joint/correlated via policy likelihoods) → Cheating. — [Solinas 2019](https://ar5iv.arxiv.org/html/1903.09604), [Rebstock 2019](https://ar5iv.labs.arxiv.org/html/1905.10911)
- DouZero+ ablates one component (next-player hand classifier) and coach. It has a true-hand pre-experiment but no rule-only, generative or search rungs. — [DouZero+](https://arxiv.org/html/2204.02558v1)
- Suphx ablates SL → RL → +global reward prediction → +oracle guiding (a training-signal ladder, not a belief-inference ladder). — [Suphx](https://ar5iv.labs.arxiv.org/html/2003.13590)
- LBS compares learned vs exact belief within search, but not rule vs discriminative vs generative as input features. — [LBS](https://arxiv.org/abs/2106.09086)

### Inferences
- **Precise gap statement:**
  - No published work I found measures, *in one game under one training budget*, the marginal contribution of (i) a rule-based possibility filter, (ii) a discriminative per-tile owner classifier, (iii) a joint generative hand model, used both as **policy input features** and (iv) as a **sampler for test-time search** vs uniform determinization, against an oracle-information policy.
  - Nothing of this kind exists for any climbing/shedding game (DouDizhu, Big 2, Lexio).
  - The proposal's claim in §5.3 ("기존 연구는 … 하나만 제안") should be softened. It should cite Solinas 2019 / Rebstock 2019 as a partial precedent (multi-level inference comparison with a cheating upper bound in Skat), then state the difference: features for an RL policy plus a generative sampler, in a climbing game.
- Answer to "why do this if it already works in poker etc.": in poker (ReBeL/Pluribus), private hands are enumerable, so belief is exact and no learned model is needed. In Hanabi, exact belief is feasible for 5-card hands but not larger, which is why LBS exists. In Skat, learned inference helps, but the effect varies by game type (null/suit vs grand). In Bridge bidding, explicit belief was claimed unnecessary. So "works elsewhere" is game-dependent, and the decomposition tells which component carries the value in a new structure (multi-opponent, shedding, combination-based).

### Gaps
- Not checked this session: Doppelkopf, Hearts or Mahjong (e.g., later Mahjong agents beyond Suphx) papers with multi-level inference ablations. A full survey (e.g., 2020–2026 imperfect-information game AI surveys) was not read.

## Game features that modulate belief usefulness (leakage, number of opponents, deck size) and known pitfalls

### Takeaway
There is no systematic cross-game study relating belief-module gains to leakage rate, opponent count or deck size. Only within-game hints exist: role (DouDizhu Peasant > Landlord), game type (Skat grand < suit/null), game phase (benefit narrows as information sets shrink) and hidden-information size (LBS motivated by 6–7-card Hanabi). The main pitfalls are strategy fusion and non-locality in PIMC, oracle "upper bounds" that are not upper bounds, accuracy–performance mismatch, and generative models producing illegal samples.

### Cited Findings
- **Role dependence:** DouZero+ gains concentrate on Peasants; Landlord benefits less with weak hands. — [DouZero+](https://arxiv.org/html/2204.02558v1)
- **Game-type dependence:** Skat grand games show small or non-significant inference gains vs suit/null. — [Solinas 2019](https://ar5iv.arxiv.org/html/1903.09604)
- **Phase dependence:** Inference advantage narrows as information sets shrink (converging around trick 6), and the soloist (who knows the skat) has lower inference accuracy. — [Solinas 2019](https://ar5iv.arxiv.org/html/1903.09604)
- **Hidden-information size:** Exact-belief cost "scales poorly with the amount of hidden information", which motivates learned belief. — [LBS](https://arxiv.org/abs/2106.09086)
- **Strategy fusion / non-locality:** These are named as known PIMC problems in trick-taking card games, motivating αμ and recursive search. — [Edelkamp, Knowledge-Based Paranoia Search](https://arxiv.org/pdf/2104.05423) (search-snippet level). MAPLE (CoG 2026) also cites strategy fusion as PIMC's limitation. — [MAPLE](https://arxiv.org/abs/2605.24139)
- **Accuracy ≠ decision quality; cheating ≠ upper bound:** PI100 > PI20 in accuracy but worse in null games, and Cheating Kermit loses to CLI in suit and grand games. — [Rebstock 2019](https://ar5iv.labs.arxiv.org/html/1905.10911)
- **Illegal samples from generative models:** GO-MCTS's transformer can generate impossible histories. — [GO-MCTS](https://arxiv.org/pdf/2404.13150)
- **Larger inputs slow learning:** DouZero+ OM starts worse than DouZero and needs longer training to overtake. — [DouZero+](https://arxiv.org/html/2204.02558v1)

### Inferences
- Lexio-specific hypotheses the decomposition could test:
  - With 3 players and 36 tiles (12 each), hidden information per opponent is smaller than in DouDizhu. Belief may matter mostly in mid-game, when "who can still beat X" is uncertain, and fade in endgames, by analogy with the Skat trick-6 convergence.
  - Pass actions leak "cannot beat X" constraints. That is exactly what B1 encodes, so B1 may capture much of the gain if leakage is high. This is a testable prediction.
- Recommended controls borrowed from prior work:
  - Equalize training length, since belief inputs may need longer training (DouZero+).
  - Report belief accuracy *and* decision metrics separately, and expect them not to align (Rebstock).
  - Report the VAE sample rejection rate (GO-MCTS).
  - Compute-match B4 against uniform PIMC (Solinas reports per-move cost).

### Gaps
- No cross-game meta-analysis or theory linking leakage rate or opponent count to belief benefit was found.
- Long et al. 2010's leaf-correlation, bias and disambiguation analysis is the closest theory, but it was not verified this session.
- Effects of the number of opponents (3 vs 4 vs 5 players) on belief value: no source found.

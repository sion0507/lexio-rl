# Fair RL algorithm comparisons in imperfect-information games, and what changes in 3+ player free-for-all settings

Scope: evidence for the Lexio Q1 design (PPO vs MC Q vs SARSA vs Q-learning, shared encoder/action scorer, equal training rounds, 5 configs × 2 seeds tuning, 3 seeds) and for answering the professor's question: "if a method already works elsewhere, why study it in Lexio?"
Research date: 2026-11-18. Items marked **[unverified]** were not confirmed against a primary source in this session (some come from background knowledge or from search-result summaries).

---

## Q1. Are RL algorithm rankings stable across environments, or do they change with environment features, tuning, and seeds?

### Takeaway
No. Across the RL methodology literature, algorithm rankings depend on the environment, implementation details, hyperparameter budget, and number of seeds. Even the paper behind "PPO is strong in imperfect-information games" (Rudolph et al.) says outright that it does not expect its ranking to hold universally. So whether a ranking carries over to a new game is an empirical question, and a properly controlled study answers it with evidence instead of assuming it.

### Cited Findings
**Author-stated non-generality in the key IIG paper**
- Rudolph et al. write: "We do not believe that the relative performance of the algorithms we evaluated would be universally consistent" across adversarial imperfect-information games. They also say their results reflect "our particular experimental conditions" (default hyperparameters, which hyperparameters were tuned, the tuning method, evaluation at 10M steps) — [arXiv 2502.08938v3 HTML](https://arxiv.org/html/2502.08938v3)
- In the same paper, the entropy coefficient was the most important hyperparameter for policy-gradient methods, ranked by a random-forest importance analysis (Appendix F, Fig. 10). The best average exploitability came at coefficients of 0.05–0.2, "much higher than standard ones"; library defaults are 0 or 0.01, and CleanRL uses 0.01 or 0.001 (Appendix E/F, Table 6). The ranking therefore depends on tuning one non-default hyperparameter — [arXiv 2502.08938v3 HTML](https://arxiv.org/html/2502.08938v3)

**General deep-RL methodology evidence**
- Henderson et al. (AAAI 2018) show that hyperparameters, codebases, random seeds, and environment properties all change reported results substantially. Small changes can produce large differences. They argue for multiple trials and significance testing, and warn that non-determinism and the lack of significance testing make results easy to misread — [AAAI page](https://ojs.aaai.org/index.php/AAAI/article/view/11694), [arXiv 1709.06560](https://arxiv.org/abs/1709.06560)
  - **[unverified detail]** The well-known example in that paper: two groups of 5 seeds of the same algorithm and hyperparameters (TRPO, HalfCheetah) gave statistically different learning curves, and no single algorithm was best on all MuJoCo tasks. Check against the PDF before quoting numbers.
- Engstrom et al. ("Implementation Matters in Deep Policy Gradients: A Case Study on PPO and TRPO," ICLR 2020) find that "code-level optimizations", meaning implementation details outside the core algorithm, explain most of PPO's reward advantage over TRPO. Their conclusion is that attributing performance gains in deep RL is hard — [arXiv 2005.12729](https://arxiv.org/abs/2005.12729)
- Andrychowicz et al. ("What Matters in On-Policy RL? A Large-Scale Empirical Study") trained more than 250,000 agents over more than 50 implementation choices on 5 continuous-control environments. They argue that published algorithm descriptions leave out implementation details, which makes progress hard to attribute — [arXiv 2006.05990](https://arxiv.org/abs/2006.05990). The arXiv page lists no venue; it is commonly cited as ICLR 2021 **[venue unverified this session]**.
- Agarwal et al. ("Deep RL at the Edge of the Statistical Precipice," NeurIPS 2021 Outstanding Paper) show that point estimates from a few runs can produce conclusions that differ substantially from a proper statistical analysis. In their Atari 100k case study, and in prior comparisons on ALE, Procgen, and DM Control, the conclusions changed. They recommend interval estimates, performance profiles, and the interquartile mean (IQM), and released the `rliable` library — [arXiv 2108.13264](https://arxiv.org/abs/2108.13264)
- Jordan et al. ("Evaluating the Performance of RL Algorithms," ICML 2020) ask which algorithms perform well across many environments with little or no environment-specific tuning. They propose "performance percentiles" to normalize across environments and count tuning cost as part of an algorithm's performance — [arXiv 2006.16958](https://arxiv.org/abs/2006.16958), [ICML page](https://icml.cc/virtual/2020/poster/6301). The ranking results themselves were not retrieved this session.
- Patterson, Neumann, White & White ("Empirical Design in Reinforcement Learning," JMLR 25(318), 2024) is a 63-page guide covering statistical assumptions behind performance measures, performance variation, hypothesis testing, comparing multiple agents, building baselines, hyperparameter handling, and experimenter bias. It documents common mistakes in published work — [JMLR page](https://jmlr.org/papers/v25/23-0183.html), [arXiv 2304.01315](https://arxiv.org/abs/2304.01315)
- Obando-Ceron & Castro ("Revisiting Rainbow," ICML 2021) re-ran Rainbow's ablations in small environments. In aggregate the results matched the original paper, but "the impact resulting from each algorithmic component can vary from environment to environment". For example, distributional RL helped only when combined with another component. Changing DQN's loss and optimizer also gave large gains — [PMLR](https://proceedings.mlr.press/v139/ceron21a.html), [arXiv 2011.14826](https://arxiv.org/abs/2011.14826)

**Within-game evidence that MC vs TD vs actor-critic depends on setup (DouDizhu)**
- DouZero (ICML 2021), Section 5.5, Fig. 7: replacing the DMC objective with TD (SARSA) showed no clear benefit. DMC learned "slightly faster than SARSA" in wall-clock time and sample efficiency. An actor-critic variant (Q critic with action features, actor with action masks) "fails". Caveat: each variant was a single run, and the authors say more study is needed. DouZero trained 30 days on 4× 1080 Ti and 48 CPU cores — [ar5iv 2106.06135](https://ar5iv.labs.arxiv.org/html/2106.06135)
- DouZero's reasons for MC over Q-learning: overestimation from the max operator, slow bootstrapping with sparse reward and long horizons, and the wall-clock cost of a max over variable legal actions. Its reason for MC over policy gradient: classifier-style PG outputs "cannot use the action features to reason about previously unseen actions" — [ar5iv 2106.06135](https://ar5iv.labs.arxiv.org/html/2106.06135)
- PerfectDou (NeurIPS 2022) is PPO + GAE actor-critic with "perfect-training-imperfect-execution" (the critic sees global information during training) and claims to beat all existing DouDizhu AIs — [arXiv 2203.16406](https://arxiv.org/abs/2203.16406). The abstract gives no head-to-head numbers against DouZero.

### Inferences
- In the same game, DouZero reports actor-critic failing, while PerfectDou reports a PPO actor-critic winning once it adds perfect-information critic distillation and reward shaping. The MC-vs-PG verdict changed with the architecture and training signal, not just with the game. This directly supports the Lexio design choice of holding the encoder and action scorer fixed. Note that DouZero's actor used action masks over a fixed output, while Lexio (like Big 2 2026) scores each legal action from its features. That removes DouZero's main stated objection to PG (no generalization over action features).
- Given Henderson/Agarwal/Patterson, the Lexio plan (≥3 seeds, 95% CIs, equal tuning budget, tuning selection on 2 seeds) is an improvement over Big 2's single seed. Three seeds is still very few by Agarwal et al.'s standards. Report IQM or per-seed results and CIs (e.g., bootstrap) and avoid strong claims from non-overlapping means alone.
- Rudolph et al. found that entropy coefficient choice drives the PG ranking. An equal 5-config budget is fair in count, but whether it is fair in coverage depends on whether each method's 5 configs span its most important hyperparameter. PPO's 5 configs cover entropy, the known dominant knob. The value-based methods' 5 configs (ε schedule × learning rate) may or may not cover theirs; target-update period, replay, and reward scale are candidates. Jordan et al.'s framing ("performance including tuning cost") is a defensible way to justify an equal-budget protocol.

### Gaps
- No primary source found that directly measures algorithm-ranking flips between 2-player and 3+-player versions of the same imperfect-information game with controlled tuning. That looks like an open gap, which supports Lexio's contribution, but this search was not exhaustive.
- Exact numbers from Henderson et al. (seed-split experiment) and Jordan et al. (ranking table) were not retrieved.

---

## Q2. Specific claims about PPO in imperfect-information games, and their stated limitations

### Takeaway
The "vanilla PPO is surprisingly strong" claims rest on (a) Rudolph et al.: 2-player zero-sum games only, exploitability metric, heavy tuning with high entropy; (b) Patwa (Big 2): one seed, no tuning procedure, unequal reward scaling, short training budget; (c) MAPPO: cooperative games only. None of them tests a 3+ player free-for-all with graded scores under a fair multi-seed protocol, which is exactly the gap Lexio Q1 fills.

### Cited Findings
**Rudolph et al., "Reevaluating Policy Gradient Methods for Imperfect-Information Games" (arXiv 2502.08938, first posted Feb 2025; ICLR 2026)**
- Authors: Max Rudolph, Nathan Lichtlé, Sobhan Mohammadpour, Alexandre Bayen, J. Zico Kolter, Amy Zhang, Gabriele Farina, Eugene Vinitsky, Samuel Sokota — [search/listing](https://mlanthology.org/iclr/2026/rudolph2026iclr-reevaluating/), [Farina's page](https://www.mit.edu/~gfarina/2026/iclr26_reevaluating)
- Games: five two-player zero-sum games (2D5F Liar's Dice, 3x3 Dark Hex, Phantom Tic-Tac-Toe, 3x3 Abrupt Dark Hex, Abrupt Phantom Tic-Tac-Toe). An earlier arXiv version used 4 games and 5,600 runs — [arXiv HTML v3](https://arxiv.org/html/2502.08938v3)
- Algorithms: NFSP (FP), PSRO (DO), ESCHER (CFR), R-NaD, PPO, PPG, MMD. All use the same 3×512 MLP with Adam — [arXiv HTML v3](https://arxiv.org/html/2502.08938v3)
- Protocol: 50 configurations per game-algorithm pair (defaults multiplied or exponentiated by random powers of 2), 3 seeds, 10M steps. Then the top 5 configurations are re-run with 10 fresh seeds each. That is about 7,000 runs (5 games × 7 algorithms × (50×3 + 5×10) = 7,000) and over 345,000 CPU hours — [arXiv HTML v3](https://arxiv.org/html/2502.08938v3)
- Metrics: exact exploitability (their exp-a-spiel package, [github.com/gabrfarina/exp-a-spiel](https://github.com/gabrfarina/exp-a-spiel)) plus head-to-head expected return with seats alternated — [arXiv HTML v3](https://arxiv.org/html/2502.08938v3)
- Findings: FP-, DO-, and CFR-based methods did not beat generic PG. ESCHER was "uniformly noncompetitive", PSRO was largely noncompetitive, NFSP and R-NaD sometimes came close, and PPO, PPG, and MMD were strongest and roughly equal. The best entropy coefficient was 0.05–0.2 — [arXiv HTML v3](https://arxiv.org/html/2502.08938v3)
- Author-stated limitations:
  - Only 5 games, "four of which are somewhat homogeneous".
  - Only one representative each of the FP, DO, and CFR families ("dozens of variants").
  - Strong hyperparameters may have been missed if they lie "too many orders of magnitude away from the defaults" or are categorical.
  - All algorithms were still improving after 10M steps.
  - "we make no claim" that the policy-gradient hypothesis is established.
  - Source: [arXiv HTML v3](https://arxiv.org/html/2502.08938v3)
- Multiplayer/general-sum: the paper never discusses them. It scopes everything to two-player zero-sum, where exploitability is the tractable objective, and its appendix refers only to player 1 and player 2 — [arXiv HTML v3](https://arxiv.org/html/2502.08938v3). (So a "2-player only" limitation is accurate as scope, but it is not an explicitly stated limitation sentence.)

**Patwa, "Self-Play Reinforcement Learning under Imperfect Information in Big 2" (arXiv 2605.28863; v1 21 May 2026, v2 28 June 2026)**
- Venue: the arXiv page and the v2 HTML do not mention ICML 2026 or any workshop. **The proposal's "ICML 2026 Workshop" label is unverified**; cite it as an arXiv preprint unless a workshop page is found — [arXiv abs](https://arxiv.org/abs/2605.28863), [HTML v2](https://arxiv.org/html/2605.28863v2)
- Setup: 4-player Big 2. The compared methods are PPO, Monte Carlo Q, SARSA, and Q-learning, sharing an environment, input representation, training budget, and evaluation protocol. Training is 5,000 batches × 64 games (about 320k games), 7–13 hours per run on a 6-core laptop CPU — [HTML v2](https://arxiv.org/html/2605.28863v2)
- Architecture: shared card embeddings, self-attention over the hand, a state embedding, an MLP over 80-dimensional legal-action features, and a scaled dot product giving one score per legal action. That score is a logit for PPO (plus a separate value head) and a Q-value for the value-based methods — [HTML v2](https://arxiv.org/html/2605.28863v2)
- Hyperparameters: no tuning procedure is described; settings are fixed. Both families use learning rate 3e-5 and γ=0.99. Value-based methods use ε 0.5→0 linear, no replay buffer, and target sync every 10 batches. PPO's entropy coefficient was swept over {0, 0.05, 0.10}. Value-based rewards are divided by 13, while PPO uses the raw score with batch-normalized advantages — [HTML v2](https://arxiv.org/html/2605.28863v2)
- Evaluation: 1,000 four-player games per opponent pool (Random, Greedy, Smart) with the evaluated seat randomized — [HTML v2](https://arxiv.org/html/2605.28863v2)
- Results (win rate, average score):

  | Method | vs Random | vs Greedy | vs Smart |
  |---|---|---|---|
  | PPO β=0 | 85.4% (11.56) | 58.2% (4.58) | 37.1% (1.44) |
  | MC Q | 80.5% | 50.2% | 32.5% |
  | SARSA | 81.0% | 44.2% | 30.6% |
  | Q-learning | 79.2% | 49.8% | 27.3% (−0.80) |
  | PPO β=0.05 (best) | 90.1% | 64.8% | 43.5% |

  Current-policy self-play beat checkpoint self-play and Smart-only training for both PPO and MC Q — [HTML v2](https://arxiv.org/html/2605.28863v2)
- Stated limitations:
  - "each reported evaluation result is from a single training and evaluation seed"; "we interpret small differences cautiously".
  - "we do not compare against CFR or Deep CFR"; search-augmented and opponent-modeling agents are omitted.
  - MC Q "may require longer training or additional structure".
  - Conclusions are tied to a finite, short budget.
  - Future work: CFR/search/opponent modelling, longer training for value-based methods, and cross-play among independently trained agents.
  - Source: [HTML v2](https://arxiv.org/html/2605.28863v2)

**MAPPO: Yu et al., "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games" (arXiv 2103.01955)**
- PPO reaches "competitive or superior" returns and sample efficiency against off-policy MARL methods, with minimal tuning and no domain-specific changes. It was tested on particle-world, SMAC, Google Research Football, and Hanabi. Its scope is explicitly cooperative MARL — [arXiv 2103.01955](https://arxiv.org/abs/2103.01955). Venue commonly cited as NeurIPS 2022 Datasets & Benchmarks track **[unverified this session]**.

**DouZero / PerfectDou**: see Q1 above. DouZero's SARSA and actor-critic comparisons are single runs.

### Inferences
- The three "PPO is strong" results are each tied to a setting Lexio differs from:
  - Rudolph et al.: 2-player zero-sum, judged by exploitability.
  - MAPPO: fully cooperative.
  - Patwa: 4-player free-for-all, but one seed and no reported tuning for the value-based methods.
- Lexio (3–5 player free-for-all, pairwise-zero-sum graded score) sits in a cell none of them covers under fair conditions. Big 2 is the closest prior, and it has the weakest statistical support.
- In Patwa, PPO's lead over MC Q against Random is about 5 percentage points with 1,000 evaluation games per pool. The binomial standard error for a ~80% win rate at n=1000 is about 1.3pp (own calculation), so the within-run gap is probably real. Between-seed variance, however, is unknown, and the unequal reward scaling (÷13 for value-based only) is a confound. Lexio's design fixes exactly these points.
- Patwa's headline Table 1 compares an untuned PPO (β=0) against untuned value-based methods. The best PPO (β=0.05) came from a sweep that the value-based methods did not receive, so the "PPO best" claim conflates algorithm and tuning effort. This is the asymmetry the Lexio equal-budget protocol addresses.
- Rudolph et al.'s entropy finding (0.05–0.2 best) and Patwa's (0.05 best, 0.10 worse) roughly agree, which supports including {0.05, 0.1, 0.2} in Lexio's PPO grid as planned.

### Gaps
- No primary page confirming Patwa at an ICML 2026 workshop was found.
- PerfectDou's head-to-head numbers against DouZero, and whether its gains come from PPO itself or from perfect-information distillation and reward shaping, were not extracted this session.
- MAPPO's specific ablation factors (value normalization, clipping, batch size, etc.) were not extracted.

---

## Q3. What is theoretically and empirically different about 3+ player free-for-all (general-sum or constant-sum) games?

### Takeaway
The guarantees behind most imperfect-information game methods and metrics hold only in 2-player zero-sum games. Those include Nash = safe and unexploitable, CFR convergence, exploitability as a meaningful target, and self-play converging to good play. With 3+ players, Nash equilibria can lose, are not interchangeable (equilibrium selection), are PPAD-hard to compute, and CFR has no convergence guarantee. Strong multiplayer agents such as Pluribus are therefore justified empirically against humans or populations, not by equilibrium distance. Kingmaking and implicit-coalition effects appear, and self-play conventions can fail against other agents. That makes "does a 2-player-zero-sum result transfer to a 3-player free-for-all?" a genuinely open question, not a formality.

### Cited Findings
- Pluribus team (Meta AI blog): in 2-player zero-sum, "playing an exact Nash equilibrium makes it impossible to lose no matter what the opponent does", but with more players "it is possible to lose even when playing an exact Nash equilibrium strategy". It is also "not generally possible to efficiently compute a Nash equilibrium in a game with three or more players". The Lemonade Stand example shows infinitely many equilibria, and mixing them fails, which is the equilibrium-selection problem — [Meta AI blog](https://ai.meta.com/blog/pluribus-first-ai-to-beat-pros-in-6-player-poker/)
- Pluribus explicitly does not target Nash: "our goal should not be a specific game-theoretic solution concept", only an AI that "empirically defeats human opponents in the long run". Its algorithms are "not guaranteed to converge to a Nash equilibrium outside of two-player zero-sum games" — [Meta AI blog](https://ai.meta.com/blog/pluribus-first-ai-to-beat-pros-in-6-player-poker/); paper: [Brown & Sandholm, Science 2019](https://www.science.org/doi/10.1126/science.aay2400)
- How Pluribus was evaluated without exploitability:
  - Win rate against professionals in bb/100: about 5 bb/100 in the 5 humans + 1 AI format over 10,000 hands, p = 0.021. In the 1 human + 5 AI format, each human played 5,000 hands and humans lost 2.3 bb/100.
  - AIVAT variance reduction, needing "roughly 10x fewer hands".
  - Source: [Meta AI blog](https://ai.meta.com/blog/pluribus-first-ai-to-beat-pros-in-6-player-poker/)
- Outside 2-player zero-sum, CFR is not guaranteed to converge and it is unknown how close its output is to equilibrium. Computing Nash is PPAD-hard for 3+ players. Empirically, CFR reached an approximate equilibrium in 3-player Kuhn poker but not in 3-player Leduc hold'em. An exact-equilibrium agent for 3-player Kuhn still beat a range of realistic opponents — [Ganzfried et al., arXiv 1804.04789](https://arxiv.org/abs/1804.04789) **[details from a search-result summary; confirm the specific Kuhn/Leduc sentences in the PDF before quoting]**; see also [Abou Risk MSc thesis, U. Alberta (3-player limit hold'em CFR)](https://poker.cs.ualberta.ca/publications/abourisk.msc.pdf)
- ColosseumRL (n-player general-sum RL framework: Blokus, Tron, 3/4-player tic-tac-toe):
  - Nash is "a much less informative solution concept" with more players, and there is currently no satisfying solution concept for n-player general-sum games.
  - Kingmaker states, where a player who cannot win decides which other player does, are a distinct challenge for RL, and temporary alliances form easily.
  - Source: [arXiv 1912.04451](https://arxiv.org/abs/1912.04451)
- MacQueen & Wright (NeurIPS 2023), "Guarantees for Self-Play in Multiplayer Games via Polymatrix Decomposability": self-play can be guaranteed to generalize in multiplayer games only under structural conditions. In constant-sum polymatrix games with "subgame stability", no-external-regret self-play gives strategies with bounded vulnerability. Experiments use Leduc poker. The implied converse is that without such structure, self-play strategies have no performance guarantee against new opponents — [arXiv 2310.11518](https://arxiv.org/abs/2310.11518), [NeurIPS PDF](https://papers.neurips.cc/paper_files/paper/2023/file/40386e4770bebd63fdf47cbc67341c0b-Paper-Conference.pdf)
- Diplomacy is a concrete case of a 2-player result failing in the multiplayer version. DORA reached superhuman play in two-player zero-sum no-press Diplomacy "but performed poorly" in the full 7-player game with other agents. Self-play agents without human regularization (DORA, DNVI) scored only 13% and 15% against a diverse population. Human-regularized RL plus planning (Diplodocus) was needed. Venue is reported inconsistently (ICLR 2023 vs NeurIPS 2022 workshop) — [arXiv 2210.05492](https://arxiv.org/abs/2210.05492); population scores from [a secondary review](https://liner.com/review/mastering-the-game-of-nopress-diplomacy-via-humanregularized-reinforcement-learning) **[secondary source; verify the 13%/15% figures in the paper]**
- Rudolph et al.'s whole evaluation relies on exact exploitability in 2-player zero-sum games — [arXiv HTML v3](https://arxiv.org/html/2502.08938v3). This metric does not carry the same meaning in 3+ player games (see Pluribus and ColosseumRL above).

### Inferences
- **Lexio's payoff structure.** Each seat's count for settlement is w_i = n_i × 2^k_i, where n_i is its remaining hand size and k_i is its number of remaining 2s. Player i's payoff is u_i = Σ_{j≠i}(w_j − w_i) = S − N·w_i, where S is the sum of those counts and N is the player count. [Didanonia's official scoring guide](https://lexio.co.kr/bbs/board.php?bo_table=0107)
  - The game is constant-sum (Σ u_i = 0). Payoffs decompose pairwise, which resembles the constant-sum polymatrix structure in MacQueen & Wright, but the play dynamics are not pairwise. The polymatrix guarantees should therefore not be assumed to apply. This is worth a sentence in the proposal as an open question.
  - Your payoff rises with other players' counts after applying the multiplier. Late in a round, a player who cannot go out first can still choose whom to block. That is a kingmaking and implicit-coalition channel absent in 2-player games.
- **Which assumptions break, by method:**
  - PPO/MMD self-play: Rudolph et al.'s justification (low exploitability, links to MMD/regularized equilibrium learning in 2-player zero-sum) does not transfer. In 3+ players, low single-agent exploitability does not imply safety, and there is no unique target.
  - MC Q / SARSA / Q-learning: treating the other players as part of the environment makes the environment non-stationary under self-play in any number of players. With N−1 co-adapting opponents, though, the "environment" is a mixture of co-players, and the target can drift more.
  - CFR-family (not in Q1): loses its convergence guarantee (Pluribus, Ganzfried).
  - So Q1 tests whether PPO's advantage is robust when its theoretical rationale is gone. That is a substantive question, not a rerun.
- **Evaluation design implications for Lexio:**
  - "Exploit test" (fix two seats, train a third): this measures a unilateral best-response gain, the NashConv-style component for one player. It misses coalitional deviations, where two players' behavior jointly hurts the third. It also depends on which policies occupy the fixed seats. Interpret it as one-seat exploitability against a specific co-player profile, not as overall exploitability.
  - Cross-play tables (method A in 1 seat, method B in 2 seats, and vice versa) are needed because 3-player outcomes are not pairwise transitive. A's result against a table of B,B can differ from its result against B,C. Seat rotation and reporting by co-player composition are the multiplayer analogue of Pluribus's 1+5 and 5+1 formats.
  - Mean graded score (not just win rate) matters because in a pairwise-difference scoring game, "finish 2nd with few tiles" and "finish 2nd with many tiles" differ. Methods trained on the score (MC on the final return) and methods whose ranking was judged on win rate (Patwa's 25% threshold) may rank differently. Report both metrics.
- **Answer to "why study it if methods are proven elsewhere":**
  - The "proof" is (a) 2-player zero-sum theory and benchmarks that do not cover 3+ player constant-sum free-for-all, (b) one single-seed 4-player study (Big 2), and (c) cooperative MARL.
  - The multiplayer literature (Pluribus, ColosseumRL, Diplomacy, MacQueen & Wright) shows that 2-player guarantees and results can fail in this setting.
  - A confirmation under fair, multi-seed conditions in a 3-player free-for-all is new evidence about external validity. A non-confirmation would be a substantive finding.

### Gaps
- No paper was found that runs a controlled PPO-vs-value-based comparison in the same imperfect-information game at 2 vs 3+ players. That is a likely research gap, but not confirmed exhaustively.
- No source was found that formally defines or computes exploitability for n-player climbing card games (DouDizhu papers evaluate by win rate or score against other AIs). Not searched deeply.
- Literature on "NashConv" for n-player games (e.g., Lanctot et al. 2017 PSRO) and on α-Rank / population-based evaluation for non-transitive multiplayer settings was not retrieved this session, but is relevant: α-Rank, [arXiv 1903.01373](https://arxiv.org/abs/1903.01373) **[not fetched; cite only after checking]**.

---

## Q4. Value of replication and generalization studies: is "testing whether a known method transfers to a new game" a recognized contribution?

### Takeaway
Yes. Venues and highly cited papers explicitly treat re-evaluation and robustness or generalization studies as contributions, provided they are rigorous and give actionable or generalizable lessons. Rudolph et al. itself is an ICLR 2026 paper whose contribution is re-testing conventional wisdom, not a new algorithm.

### Cited Findings
- TMLR acceptance criteria:
  - "novelty of the studied method is not a necessary criterion for acceptance".
  - Reviewers should not penalize work "because it isn't achieving a new state-of-the-art".
  - "a proper reproducibility report that systematically studies the robustness or generalizability of a published method" can qualify if it "lays out actionable lessons". Without generalizable insight, it is unlikely to interest readers.
  - Source: [TMLR acceptance criteria](https://jmlr.org/tmlr/acceptance-criteria.html)
- Rudolph et al. (ICLR 2026) frame the paper as asking whether conventional wisdom (game-theoretic methods > generic PG in IIGs) holds, and the answer is a large re-evaluation, not a new method — [arXiv 2502.08938](https://arxiv.org/abs/2502.08938)
- Revisiting Rainbow (ICML 2021) re-tests a known method in different (smaller) environments. It finds aggregate consistency but environment-dependent component effects, and asks reviewers "to avoid dismissing empirical work that focuses on smaller-scale environments" — [PMLR](https://proceedings.mlr.press/v139/ceron21a.html)
- Engstrom et al. (ICLR 2020) and Agarwal et al. (NeurIPS 2021 Outstanding Paper) are top-venue papers whose contribution is re-examining existing methods and claims — [arXiv 2005.12729](https://arxiv.org/abs/2005.12729), [arXiv 2108.13264](https://arxiv.org/abs/2108.13264)
- MAPPO's contribution is showing that an existing algorithm (PPO) transfers to cooperative multi-agent benchmarks — [arXiv 2103.01955](https://arxiv.org/abs/2103.01955)
- Patwa (2026) presents Big 2 as "a controlled testbed" for comparing existing algorithms under imperfect information and multiplayer interaction. It is a known-methods-on-a-new-game study, and its future work explicitly calls for more seeds, longer training, and cross-play — [arXiv 2605.28863](https://arxiv.org/abs/2605.28863)
- Charlesworth (2018) applied PPO self-play to 4-player Big 2. Its contribution was transferring a known method to a new multiplayer imperfect-information game — [arXiv 1808.10442](https://arxiv.org/abs/1808.10442) (abstract not re-fetched this session)

### Inferences
- For the professor's question, the defensible framing is: "We test the external validity of a claim whose theoretical support (2-player zero-sum) does not cover our setting, and whose only direct evidence in a similar game (Big 2) is single-seed with asymmetric tuning."
- Outcomes are informative in every direction:
  - PPO wins under fair tuning and multiple seeds: the claim is strengthened beyond its theory.
  - The ranking flips or collapses into ties: it was an artifact of tuning or seeds, or it does not survive the change to free-for-all graded scoring.
  - Curves cross (MC catches up later): the result depends on budget, consistent with Rudolph's and Patwa's "still improving" caveats.
- Per TMLR's bar, the study should state its "actionable lessons", e.g.:
  - Is PPO's entropy sensitivity the same in 3-player free-for-all?
  - Does reward scaling explain value-based underperformance?
  - Does the ranking hold against all co-player compositions?
- Q2 (belief ablation) adds methodological novelty on top. Q1 alone can be justified as rigorous replication or generalization.

### Gaps
- No OpenReview reviewer comments for Rudolph et al. (ICLR 2026) were retrieved, so how reviewers judged its novelty is unknown.
- No general "external validity in ML" methodology paper was retrieved this session (e.g., work on benchmark-lottery effects). It may be worth a follow-up search ("benchmark lottery", Dehghani et al. 2021, [arXiv 2107.13586](https://arxiv.org/abs/2107.13586) **[not fetched]**).

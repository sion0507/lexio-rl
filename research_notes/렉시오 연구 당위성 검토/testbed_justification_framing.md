# Testbed justification and "not just applying methods" framing for Lexio research

Scope: how game-AI papers justify a new or less-studied game as a testbed, how to turn "does known method X still work in game Y?" into an informative hypothesis, and how controlled variation of game features lets findings generalize. Written for the Lexio proposal (`docs/proposal.md`: Q1 = fair PPO / MC Q / SARSA / Q-learning comparison; Q2 = stepwise belief ablation B0–B4 + Oracle), in response to the critique "many imperfect-information game studies exist; why Lexio, and if known methods work, why research it?"

Research date: 2026-11-18. Tool budget was limited (about 18 calls). Items marked **[unverified]** were not fetched in this session and must be checked before citing.

---

## Q1. How do benchmark/testbed papers justify a new game, and which properties do they cite?

### Takeaway
Successful "new game" papers do not argue "nobody has studied this game". They argue that the game **isolates or combines a property that existing testbeds lack, and that this property breaks an assumption existing methods rely on** (Hanabi: not two-player zero-sum, so equilibrium guarantees don't transfer; DouDizhu: huge legal-action set that changes every turn). They then **show that existing strong methods fall short** on it and release an environment plus an evaluation protocol.

### Cited Findings
- **Hanabi Challenge (Bard et al., AIJ 2020)** frames itself as continuing the chess → Go → Atari → poker lineage of "sophisticated yet well-defined challenges". It proposes Hanabi for "novel problems" that come from combining "purely cooperative gameplay with two to five players and imperfect information" — [arXiv 1902.00506](https://arxiv.org/abs/1902.00506)
- Hanabi's core argument is an **assumption-breaking** one. In two-player zero-sum games, equilibria are interchangeable, so finding any equilibrium gives a worst-case guarantee. "Since Hanabi is neither (exclusively) two-player nor zero-sum, the value of an agent's policy depends critically on the policies used by its teammates", and inferior equilibria are hard for independently trained agents to escape (Sec. 1) — [arXiv 1902.00506 PDF](https://arxiv.org/pdf/1902.00506)
- Hanabi also argues that imperfect information "entangles" behaviour across observed states, so single-action exploration (ε-greedy, entropy regularization) can misjudge the value of exploratory moves — [arXiv 1902.00506 PDF](https://arxiv.org/pdf/1902.00506)
- Hanabi supports its claims with **evidence that existing methods are insufficient**. Rainbow and ACHA (population-based actor-critic) do not reach the best hand-coded bot in 2-player games, and do not beat any hand-coded bot with more than two players. Learning agents "fall far short" of rules for 3 and 5 players. Results are reported **separately for each player count, 2–5** (Table 1, Fig. 2) — [arXiv 1902.00506 PDF](https://arxiv.org/pdf/1902.00506)
- Hanabi defines **two challenge settings** with separate protocols: self-play, and ad-hoc teams (scored with held-out partners from a diverse pool) — [arXiv 1902.00506 PDF](https://arxiv.org/pdf/1902.00506)
- **DouZero (Zha et al., ICML 2021)** justifies DouDizhu as "a very challenging domain with competition, collaboration, imperfect information, large state space", and especially "a massive set of possible actions where the legal actions vary significantly from turn to turn" — [arXiv 2106.06135](https://arxiv.org/abs/2106.06135)
- **RLCard (Zha et al. 2019)** justifies card games through RL-specific challenges: large action spaces (DouDizhu about 10^4 actions from card combinations), sparse rewards (Mahjong wins are rare), multiple agents that must both compete and cooperate, and familiar rules (hundreds of millions of players, so rules are cheap to learn). Source: search-result summary; the full challenges section was not read — [arXiv 1910.04376](https://arxiv.org/abs/1910.04376)
- **MinAtar (Young & Tian 2019)** justifies a *simplified* testbed by **what it lets you do scientifically**. It separates behavioural learning from representation learning, and uses the compute it saves for step-size sweeps and more seeds than are typical on ALE, for better reproducibility — [arXiv 1903.03176](https://arxiv.org/abs/1903.03176)
- **MiniHack (Samvelyan et al. 2021)** justifies a sandbox for designing custom testbeds on NetHack mechanics. It argues that environments built for specific open RL problems are hard to extend to richer settings — [arXiv 2109.13202](https://arxiv.org/abs/2109.13202)
- **Procgen (Cobbe et al. 2020)** argues that "diverse environment distributions are essential to adequately train and evaluate RL agents", and uses procedural generation to measure generalization rather than single-environment performance — [arXiv 1912.01588](https://arxiv.org/abs/1912.01588)
- **Long et al. (AAAI 2010)** give a different, analytic kind of justification. Trick-taking card games are interesting because "each play reveals a card", so information sets shrink quickly. In poker, actions "do not directly reveal any hidden information". The game's **information-revelation structure** determines which algorithm family fits — [AAAI 2010](https://ojs.aaai.org/index.php/AAAI/article/view/7562)

### Inferences
- The properties these papers cite, mapped to Lexio, all need checking against the actual rules:
  - **Multiplayer, not two-player zero-sum.** Lexio is pairwise zero-sum in total score but has 3–5 players in free-for-all. Hanabi's argument carries over directly: equilibrium interchangeability and worst-case guarantees from two-player zero-sum theory do not hold, so results such as Rudolph et al. (ICLR 2026, two-player only, which the proposal itself lists as a limitation) are not guaranteed to transfer. This is the strongest single "why Lexio" argument and is **assumption-breaking**, not novelty-based.
  - **Variable player count from one rule set, with deck size scaled per count** (3p: 1–9, 4p: 1–13, 5p: 1–15; hand size 12/13/12). This is a built-in controlled variable that Big 2 (fixed 4p) and DouDizhu (fixed 3p, asymmetric roles) lack.
  - **Graded pairwise score.** Each remaining 2 doubles the hand count used for settlement, which changes the risk of saving 2s to retake the lead. DouDizhu and Big 2 RL papers mostly optimize win rate or a team score. [Didanonia's official scoring guide](https://lexio.co.kr/bbs/board.php?bo_table=0107)
  - **Climbing-game information structure.** Every play reveals tiles, as in Long et al.'s trick-taking domain, so disambiguation is moderate-to-high. Passes reveal only *negative* information, which is a distinctive inference signal.
- Lexio should be framed as a **controlled member of the climbing-game family** (Big 2, DouDizhu, GuanDan), not as an exotic one-off. The family framing lets results speak to a class of games.
- The professor's objection matches what Hanabi pre-empts: "poker is solved, so why Hanabi?" Hanabi's answer is "poker's solution concept relies on 2p zero-sum; Hanabi breaks it, and here is evidence that SOTA methods fail". Lexio's analogous answer is "Rudolph et al.'s and Big 2's PPO results are 2p-zero-sum / fixed-4p / win-rate results; Lexio varies exactly those axes".

### Gaps
- I did not fetch Pgx, OpenSpiel, DeepNash (Stratego), Suphx/Mjx (Mahjong), GuanDan, Bridge or Diplomacy justification text this session. **[unverified]** candidate URLs: OpenSpiel [arXiv 1908.09453](https://arxiv.org/abs/1908.09453); Pgx [arXiv 2303.17503](https://arxiv.org/abs/2303.17503); DeepNash [arXiv 2206.15378](https://arxiv.org/abs/2206.15378) (from memory: it emphasizes Stratego's very large game tree and long horizon, and that search-based imperfect-information methods don't scale); Suphx [arXiv 2003.13590](https://arxiv.org/abs/2003.13590); NLE [arXiv 2006.13760](https://arxiv.org/abs/2006.13760); no-press Diplomacy (Paquette et al. 2019) [arXiv 1909.02128](https://arxiv.org/abs/1909.02128).
- RLCard's full "challenges" section was not read; the summary above comes from a search snippet.

---

## Q2. Papers that systematically vary game parameters to test when a method helps

### Takeaway
The canonical template for imperfect-information games is Long et al. (2010). They define a few **game-tree properties**, vary them in synthetic games to map where a method (PIMC) succeeds or fails, and then **measure the same properties in real games** to predict the method's performance there. Hanabi reports every result **by player count (2–5)**, and the trends are non-monotonic. Both patterns fit Lexio's built-in knobs (player count, revealed information, scoring rule).

### Cited Findings
- **Long, Sturtevant, Buro, Furtak (AAAI 2010)**: "we use synthetic game trees to identify game properties that result in strong or weak performance for PIMC", then "show how these properties can be detected in real games". Their stated goal is to "decide a priori whether PIMC search will be an effective approach to new and unexplored games" — [AAAI 2010](https://ojs.aaai.org/index.php/AAAI/article/view/7562), [PDF](https://cdn.aaai.org/ojs/7562/7562-13-11092-1-2-20201228.pdf)
- Long et al.'s experimental design: synthetic trees with depth 8, 8 worlds per player (chance node size 64), and swept parameters (lc, b, df). There are 10,000 trees per parameter triple and 2 games per tree with sides swapped. PIMC and a random player are both scored against a CFR Nash player — [PDF](https://cdn.aaai.org/ojs/7562/7562-13-11092-1-2-20201228.pdf)
- Findings: PIMC is worst when leaf correlation is low. Extreme bias helps PIMC slightly. A mid-range disambiguation factor is worst in absolute terms, but PIMC's *gain over random* rises with disambiguation. With high disambiguation (0.7–0.9), low correlation actually helps PIMC — [PDF](https://cdn.aaai.org/ojs/7562/7562-13-11092-1-2-20201228.pdf)
- They note that a real game is "not a single measurement point" but a **cloud of parameters that depends on each hand**. They suggest choosing techniques hand by hand — [PDF](https://cdn.aaai.org/ojs/7562/7562-13-11092-1-2-20201228.pdf)
- **Hanabi Challenge** reports every baseline separately for 2, 3, 4 and 5 players. Learning agents come closest to rule-based bots at 4 players and "fall far short" at 3 and 5. ACHA appears stuck in a local minimum "in all but the four player setting" — [arXiv 1902.00506 PDF](https://arxiv.org/pdf/1902.00506)
- **ISMCTS (Cowling, Powley, Whitehouse, IEEE TCIAIG 2012)** compares cheating (perfect-information) UCT, determinized UCT and ISMCTS across three structurally different games: Lord of the Rings: Confrontation, Phantom (4,4,4) and Dou Di Zhu. Each algorithm's strength is tied to game features: branching factor, whether actions are observable, and strategy fusion. Example: there was no significant difference among ISMCTS variants in LOTR:C, but MO-ISMCTS was significantly better in Phantom (4,4,4) — [White Rose eprint](https://eprints.whiterose.ac.uk/75048/1/CowlingPowleyWhitehouse2012.pdf)
- **Procgen** uses procedural generation to separate training from test distributions in order to measure generalization — [arXiv 1912.01588](https://arxiv.org/abs/1912.01588)
- **MinAtar** shrinks the observation (10×10×n binary) to isolate behavioural from representational challenges — [arXiv 1903.03176](https://arxiv.org/abs/1903.03176)
- No paper found sweeps the *amount* of hidden information within one card game and compares determinization against learned-belief agents. A search for this pattern returned only belief-representation comparisons (constraint-based vs probabilistic belief in hidden-identity games, [arXiv 2507.19263](https://arxiv.org/abs/2507.19263)) and a public/private belief-mixing parameter λ ([arXiv 2405.14346](https://arxiv.org/abs/2405.14346)). Both vary the *agent*, not the game.

### Inferences
- **Controlled-variable designs feasible in a Lexio engine.** Each is one config flag, and together they turn "does X work in Lexio" into "how does X's benefit change with feature F":
  1. **Player count 3/4/5** (native rule). Report Q1 and Q2 results per player count, as Hanabi does. Hypothesis: the belief benefit (B2/B3 − B0) shrinks or grows with the number of opponents, since more opponents means more hidden tiles but more public plays.
  2. **Information revealed.** An ablation where the remaining tile *counts* of each opponent are hidden versus public. Another where the public play history is truncated (the agent sees only the last k tricks). These directly vary the disambiguation factor.
  3. **Scoring rule.** Graded pairwise score versus binary win/lose versus rank-based. Hypothesis: graded scoring raises the value of opponent-hand inference late in the round (deciding whether to dump high tiles), so the B-ladder gains should be larger under graded scoring.
  4. **Oracle scope.** Oracle that sees all opponents versus only the next player (DouZero+ predicts only the next player). This separates "who matters" from "how much information".
- A cheaper Long-style move is to **measure lc / b / df (or the simpler oracle gap below) on Lexio's 3p/4p/5p variants with random playouts**, and place Lexio next to Skat/Hearts (high correlation, df ≈ 0.6) and Kuhn poker (df = 0). This gives a quantitative "Lexio differs from poker in X" statement without any new learning runs.
- Even if the main experiment stays at 3p (per the proposal), measuring the oracle gap at 3p/4p/5p is a low-cost generalization check.

### Gaps
- I did not find a published sweep of hidden-information quantity within one climbing or trick-taking game. This is a possible novelty point for Lexio, but the absence is only "not found in a limited search".
- I did not fetch Sturtevant's multiplayer UCT/Hearts analyses or Ludii/GGP "game feature" studies. **[unverified]** whether they contain player-count sweeps relevant here.

---

## Q3. Reviewer reactions to "applying existing methods to a new game", and what turns such papers into accepted contributions

### Takeaway
I could not retrieve actual OpenReview review text through web search, because review pages are poorly indexed. Indirect evidence from accepted papers shows four ways a "known methods, new game" study becomes a contribution: (1) **assumption-breaking**: the game violates a premise of prior results; (2) **re-evaluation under fair protocol**, which overturns or confirms folklore (Rudolph et al.); (3) **mechanism or predictor analysis**, which explains *why* a method works (Long et al. "resolve this discrepancy"); (4) **surprising negative or null results that are measured and explained** (ISMCTS on Dou Di Zhu).

### Cited Findings
- **Long et al. (2010)** is itself a "known method" paper. PIMC was old and criticized (Russell & Norvig called it a course of action "no sane person would follow"). The contribution was explaining a discrepancy: "If PIMC was fundamentally the wrong approach, one would expect" no strong program to use it. The paper presents itself as "the first attempt to answer why PIMC has been successful in practice" — [PDF](https://cdn.aaai.org/ojs/7562/7562-13-11092-1-2-20201228.pdf)
- **ISMCTS (TCIAIG 2012)** reports an informative near-null result on Dou Di Zhu: overall ISMCTS (42.3%) ≈ determinized UCT (43.6%), against cheating UCT at 56.5%. The authors then decompose results by deal category to show *where* each method helps. They call it "a highly unusual feature of this game" that hidden-information knowledge "often has little impact" — [eprint](https://eprints.whiterose.ac.uk/75048/1/CowlingPowleyWhitehouse2012.pdf)
- **Hanabi Challenge** is an accepted AIJ paper whose empirical section mostly runs **existing** algorithms (Rainbow, ACHA, BAD, rule bots). Its contribution is framed as a challenge, protocol and evidence of insufficiency, not as a method — [arXiv 1902.00506](https://arxiv.org/abs/1902.00506)
- A **position paper** argues that RL benchmarking is limited: new methods are typically justified on benchmark environments against a shifting set of baselines. Content is from a search-result summary; the paper was not read — [arXiv 2406.16241](https://arxiv.org/abs/2406.16241)
- **Recent counter-evidence relevant to H1:** Fan & Farina (arXiv preprint, May 2026, revised Nov 2026) argue that GAE adds variance in imperfect-information self-play PPO. They propose VRPO (an Expected-SARSA(λ)-style trace with PPO clipping) and report new SOTA over PerfectDou on DouDizhu. So "plain PPO + GAE" is itself being questioned in climbing games — [arXiv 2605.19235](https://arxiv.org/abs/2605.19235)

### Inferences
- **Reframing Q1 so both outcomes are informative.** Instead of asking "which of PPO/MC/SARSA/Q-learning wins in Lexio?", state a conditional hypothesis tied to a mechanism:
  - "Rudolph et al. attribute PPO's advantage to a large entropy coefficient in **2p zero-sum** games. If the advantage persists in **3–5p, graded-score** Lexio under equal tuning, the folklore generalizes beyond 2p zero-sum. If it vanishes or reverses (e.g., MC Q wins as DouZero reported), the PPO advantage is tied to the 2p-zero-sum or win-rate setting."
  - Either result updates the literature; this is the Hanabi-style "assumption-breaking" test.
  - Include the entropy-coefficient sweep as the mediator (it is already in the proposal). Also report value-based methods' sensitivity to ε. A result like "PPO wins only at entropy ≥ 0.05" is a mechanism finding.
- **Reframing Q2.** "Belief helps" is not informative by itself. "Belief gain is proportional to the oracle gap, and concentrated in the deals or phases where the oracle gap is large" is informative either way (cf. ISMCTS deal categorization). If B2–B4 gain little, the oracle gap shows whether that is because (a) hidden information doesn't matter much in Lexio, as ISMCTS found for Dou Di Zhu, or (b) the belief models are poor. Belief accuracy metrics separate (a) from (b).
- **Generic phrasing reviewers accept:** "We use Lexio as a controlled testbed in which [player count / information revealed / scoring] can be varied within a single rule set, allowing us to test whether [finding F from 2p zero-sum games] depends on [assumption A]." Avoid "first RL study of Lexio" as the lead contribution. Keep it as a secondary artifact (the environment).
- Pre-register predictions for both outcomes (what we conclude if H1 holds versus fails). This turns negative results into findings.

### Gaps
- No direct OpenReview reviewer quotes about "applying existing methods to a new game" were retrieved. Search engines did not index the review text. To fill this, browse OpenReview forums manually for game-environment submissions (e.g., ICLR/NeurIPS Datasets & Benchmarks track game environments), or for Rudolph et al.'s ICLR 2026 forum.
- **[unverified, from memory]** Classic "re-evaluation" papers that got accepted as contributions by testing existing methods: Henderson et al., "Deep RL that Matters" (AAAI 2018) [arXiv 1709.06560](https://arxiv.org/abs/1709.06560); Engstrom et al., "Implementation Matters in Deep Policy Gradients" (ICLR 2020) [arXiv 2005.12729](https://arxiv.org/abs/2005.12729); Agarwal et al., "Deep RL at the Edge of the Statistical Precipice" (NeurIPS 2021) [arXiv 2108.13264](https://arxiv.org/abs/2108.13264). Verify before citing.

---

## Q4. Quantitative measures of "hidden information importance" / value of information

### Takeaway
Two citable, cheap measures exist. (1) Long et al.'s **leaf correlation (lc), bias (b) and disambiguation factor (df)**, measured by random playouts in real games. (2) The **oracle (cheating) gap**: the performance difference between an agent that sees hidden information and one that doesn't, ideally reported **per deal**, as Cowling et al. did for Dou Di Zhu. Dou Di Zhu, the closest well-studied relative of Lexio, has an oracle advantage that is significant in only about 28% of deals. This makes "how much does hidden information matter in Lexio?" a genuinely open, measurable question rather than an assumption.

### Cited Findings
- **Definitions (Long et al. 2010):**
  - *Leaf correlation, lc* is the probability that all sibling terminal nodes have the same payoff. Low lc means "nearly always possible for a player to affect their payoff even very late in a game".
  - *Bias, b* is the probability that the game favours one player.
  - *Disambiguation factor, df* is how quickly a player's information set shrinks with depth. Trick-taking games shrink fast; in poker "no private information is directly revealed until the game is over".

  Source: [PDF](https://cdn.aaai.org/ojs/7562/7562-13-11092-1-2-20201228.pdf)
- **Measurement procedure (Long et al.):** sample terminal nodes with random playouts. Estimate bias and correlation from the local neighbourhood of "pre-terminal" nodes, which count as correlated if all move values are equal. Estimate df from the ratio of consistent worlds between a player's successive turns — [PDF](https://cdn.aaai.org/ojs/7562/7562-13-11092-1-2-20201228.pdf)
- **Measured values (Long et al.):**
  - Skat: 10,000 games per game type, 1,000 measurements per game. Hearts: 3,000 games, 500 samples each. Both show "very high" correlation (0.8 to nearly 1.0), widely varying bias, and df ≈ 0.6.
  - Where Skat sits in the synthetic map, PIMC loses only about 0.1 points per game against equilibrium and gains about 0.4 over random.
  - Kuhn poker has df = 0 and lc = b = 0.5, a region where PIMC is predicted to do poorly. This is offered as one explanation for why poker research moved to game-theoretic solutions.

  Source: [PDF](https://cdn.aaai.org/ojs/7562/7562-13-11092-1-2-20201228.pdf)
- **Oracle gap in Dou Di Zhu (Cowling, Powley, Whitehouse 2012):**
  - Over 5,000 deals, deals were categorized by whether cheating UCT beat determinized UCT at 95% significance. Cheating was significantly better in **1,421** deals, there was **no significant difference in 3,562**, and determinization was better in **17**.
  - Overall win rates as Landlord: cheating UCT 56.5%, determinized UCT 43.6%, ISMCTS 42.3%.
  - The authors: "having access to hidden information only provides a strong advantage in a minority of deals", and hidden information "is not often important in Dou Di Zhu".
  - The same text also mentions comparisons over "1000 preselected deals", so the deal count is internally inconsistent in the extracted text. The 1421/3562/17 counts sum to 5,000.

  Source: [eprint](https://eprints.whiterose.ac.uk/75048/1/CowlingPowleyWhitehouse2012.pdf)
- Cowling et al. offer branching factor as one explanation. A Dou Di Zhu leading hand can have many kicker choices, and every move a player makes belongs to the set of leading plays from their starting hand — [eprint](https://eprints.whiterose.ac.uk/75048/1/CowlingPowleyWhitehouse2012.pdf)
- Cowling et al. note that strategy fusion can be measured "albeit indirectly, for example, using the approach of Long et al." but is hard to identify in large games — [eprint](https://eprints.whiterose.ac.uk/75048/1/CowlingPowleyWhitehouse2012.pdf)
- Cowling et al. use a "cheating" agent as a benchmark because it is "expected to work very well compared to approaches that do not cheat". This is the same role as the proposal's Oracle row — [eprint](https://eprints.whiterose.ac.uk/75048/1/CowlingPowleyWhitehouse2012.pdf)

### Inferences
- **A concrete "why Lexio is interesting for belief research" measurement plan**, which needs no new methods and is cheap:
  1. **Oracle gap Δ_oracle = score(Oracle) − score(B0)**, per player count, with a per-deal distribution. Classify deals into significant and non-significant as Cowling et al. did. If Lexio's share of deals with a significant gap is clearly larger than Dou Di Zhu's ~28%, that is a quantitative answer to "what's different". If it is similar or smaller, that is also a finding, and it predicts small B-ladder gains.
  2. **Long et al. df and lc for Lexio 3p/4p/5p** via random playouts. Lexio reveals tiles on every play (positive df), and a pass reveals an upper bound on what a player can beat, which Skat/Hearts plays don't. A late play can affect both the hand count and the multiplier for remaining 2s. The effect on leaf correlation is a hypothesis to measure.
  3. **"Recoverable" fraction of the oracle gap:** (score(B_k) − score(B0)) / Δ_oracle. This normalizes belief gains by how much hidden information can matter at all, and makes results comparable across player counts and scoring rules.
  4. **Value of information per phase:** compute Δ_oracle restricted to decisions made when some opponent has ≤ k tiles left. This tests the proposal's own claim that inference matters most for the "will they shed soon?" decision.
- Positioning: B4 (sampled lookahead) is a PIMC variant. Long et al.'s lc/df predict when PIMC-style lookahead should help, so measuring them for Lexio gives H3 a principled prior.

### Gaps
- I found no standard, widely adopted "value of information" metric for multiplayer imperfect-information RL beyond oracle gaps and Long et al.'s properties. Other approaches **[unverified]**: Suphx's oracle guiding (arXiv 2003.13590) uses the oracle for training rather than measurement, and PerfectDou's perfect-information distillation is similar. Neither is a VOI metric as far as I know.
- Long et al.'s synthetic results are for **two-player** trees against a Nash player. Extending lc/b/df interpretation to 3–5 player games is unvalidated, so the Lexio measurements would be descriptive, not predictive with the same confidence.
- The Cowling et al. deal-count inconsistency (1,000 vs 5,000) was not resolved. Cite the 1421/3562/17 split as stated.

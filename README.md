# What is inside GPT-2?

GPT-2 turns every word into 768 numbers, and each number mixes many ideas together. I trained a
small network, called a sparse autoencoder, to rewrite those numbers as a short list of separate
features. Then I checked whether a person can read them.

**Result:** 38% of its features react mostly to one clear word, against 3.4% for a standard
method (PCA). It also rebuilds GPT-2's signals better than PCA when only a few features are allowed.

![Features that react mostly to one word: sparse autoencoder 38%, PCA 3.4%, single neurons 3.0%, random directions 2.1%](figures/readable.png)

## What the features react to

Many features follow a single word, such as *the* or *name*. Others follow an idea. These come from
text the network never trained on. The names are my reading of the strongest examples.

| Feature | Strongest examples | Looks like |
| --- | --- | --- |
| 666 | storm **weakened**, typhoon before **striking**, high tides **sent**, winds **struck** | Storms and their damage |
| 196 | homered **to** left field, a free throw **with**, the game was **tied** | Moments in a sports match |
| 487 | Clematis **Street**, Parkview **Drive**, Hinman **Road**, Cayuga **County** | Names of roads and places |
| 602 | ammon**ium**, benz**yl**, oxazirid**ines**, hydroxylam**ine** | Endings of chemical names |
| 540 | had not **emerged**, was never **tested**, were not **disclosed** | Verbs after *not* or *never* |
| 611 | between **2004**, between **France**, between **1840** | The word after *between* |

## My first result was wrong

This began as an exercise during my internship at iCog Labs in October 2026. I reported that my
network explained **97%** of GPT-2's signals. When I checked the result again, it was **32%**.

![97% with all tokens, 32% without the first token of each passage](figures/misleading_score.png)

GPT-2 gives the first token of every passage a signal about 35 times larger than the others. Only 25
of my 2,500 test tokens were first tokens, but they held 95% of the variation. Rebuilding those 25
was enough for an excellent score. My network had also spent 407 of its 1,024 features on them.

So I started again without first tokens, used 20 times more text, and wrote down how I would judge
the result before seeing it ([plan.md](plan.md)). The first version is kept in
[original/](original), and `check_original.py` shows the problem.

## Results

Three random starts for each setting, measured on 40,000 tokens of new text.

| Features on per token | Explained: SAE | Explained: PCA | Readable features | Return in all three runs | GPT-2's skill kept: SAE | GPT-2's skill kept: PCA |
| --- | --- | --- | --- | --- | --- | --- |
| 203 | 84% | **87%** | 31% | 40% | 97.7% | **98.9%** |
| 85 | **76%** | 69% | 36% | 60% | **94.4%** | 92.9% |
| 49 | **68%** | 58% | 38% | 77% | **88.2%** | 85.0% |
| 27 | **51%** | 47% | 35% | 72% | 71.7% | **72.9%** |

- **Explained:** the share of the variation in GPT-2's signals that is rebuilt. PCA may pick its best
  directions again for every token, which makes it a strong opponent.
- **Readable:** at least 8 of a feature's 12 strongest tokens are the same word.
- **Skill kept:** I put the rebuilt signals back into GPT-2 and measured how well it still predicts the
  next token. 0% is an average signal, 100% is the untouched model.

![Share of the signals explained against the number of features switched on](figures/explained.png)

I also trained the network on fake data with the same averages and correlations. It needed 137
features per token to explain 43%, while the real signals needed 49 to explain 68%. So the network
is finding structure in GPT-2, not only repeating simple correlations.

## Limits

- The network does not win everywhere. PCA explains more at 203 features, and keeps slightly more
  of GPT-2's skill at both ends of the table.
- "Readable" only counts features that follow one word. It misses features that follow an idea, and a
  feature that follows *the* is easy to read but not very interesting.
- One small model, one layer, 1,024 features and Wikipedia text only. Research projects use far more.
- I did not test whether changing a feature changes what GPT-2 writes.

The idea is not mine. It follows
[Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features) (Bricken et
al., 2023) and [Cunningham et al., 2023](https://arxiv.org/abs/2309.08600).

## Run it

Python 3.11 or newer. The first step downloads GPT-2 (550 MB). No graphics card is needed; training
took about 40 minutes on a laptop.

```bash
pip install -r requirements.txt
python check_original.py          # why the first result was misleading
python collect.py                 # GPT-2's signals for 260,000 tokens
python train.py real 1            # then: real 2, real 3, fake 1
python compare.py                 # against PCA and fake data
python features.py                # readable and stable features
python useful.py                  # signals put back into GPT-2
python charts.py
```

| File | What it does |
| --- | --- |
| `sae.py` | The network and its scores |
| `results/` | Every number in this page, and the strongest examples for all 1,024 features |
| `original/` | The October notebook, report and trained networks |

# Plan, written before the new results

**Question.** Can a small sparse autoencoder (SAE) split the signals inside GPT-2 into features a
person can read, and is it better at this than simpler methods?

**Data.** GPT-2 Small, output of block 6. WikiText-2, using its own train, validation and test
parts. The first token of every passage is left out.

**Networks.** 1,024 features, four penalties, three random starts each. Settings are chosen on the
validation part only. The test part is used once, for the reported numbers.

**What is measured, on test text only**

1. *Explained*: the share of the variation in the signals that the network rebuilds.
2. *Active*: the average number of features switched on for one token.
3. *Readable*: take the 12 tokens where a feature is strongest, at most two from one passage. The
   feature counts as readable when at least 8 of the 12 are the same word, ignoring capitals.
4. *Stable*: the feature has a match (cosine above 0.7) in both other random starts.
5. *Useful*: put the rebuilt signals back into GPT-2 and measure how much of its ability to
   predict the next token is kept. 0% is the average signal, 100% is the untouched model.

**Compared with** PCA using the same number of active directions, random directions, single
GPT-2 neurons, and an SAE trained on fake data that has the same averages and correlations.

**What would count against the SAE.** PCA being as readable, or the readable share being no better
than for random directions.

**Fixed before the feature results.** The readable chart shows penalty 0.004. The README lists all
four penalties.

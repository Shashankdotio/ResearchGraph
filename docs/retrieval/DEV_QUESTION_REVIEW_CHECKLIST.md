# Development question review checklist

For the developer who did not draft the question. Read the source passages yourself. Do not run any retrieval system, and do not record grades: review is not annotation.

## Each question

- [ ] It is understandable on its own.
- [ ] It asks one thing, or one clear comparison.
- [ ] The wording is mine or the drafter's, not the paper's.
- [ ] Extracted prose answers it, without any table, caption, figure or excluded page.
- [ ] The answer at the noted location matches what the question assumes.
- [ ] The evidence note says what the text says, and no more.
- [ ] Every required paper is listed, and each is really needed.
- [ ] No other paper in the corpus is also needed for a complete answer.
- [ ] The type is right.
- [ ] The evidence restrictions for its papers in CORPUS_SELECTION are respected.
- [ ] A background paper's question asks what the authors reported.
- [ ] D2's contradictory few-shot material result is not used in either direction.
- [ ] No question relies on C3's model-generated scores as evidence of which retriever is better.
- [ ] A `mismatch` question avoids the paper's own key terms and is still unambiguous.

## The set

- [ ] The type counts are 5, 5, 4, 4 and 2.
- [ ] No two questions ask the same thing.
- [ ] `check-drafts` passes with `--sources`.
- [ ] Both developers agree the paper-to-split allocation, recorded privately.
- [ ] No required paper is shared between development and test.
- [ ] At least 10 target-paper clusters are still possible for test.

## Sign-off

A question is approved when both developers confirm its wording, that the corpus can answer it, its required papers and its split. Record both names in the private file. A change to wording or required papers after that gets a new `question_version`.

Wording and required papers are frozen before any pooling.

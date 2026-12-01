# Labeling Rules: How Later Majorities Treat a Dissent

**Status:** v2, proposed final. Once the team agrees, don't change it until
everyone has finished labeling.

## What we label

Your 50 rows in `data_pipeline/labeling/labels_<yourname>.xlsx`. Each row is a
passage where a later majority opinion may refer to an earlier dissent.

The sample has 100 rows. Each of us labels 50: the same 25 rows for all three
(to measure agreement), plus 25 rows only we label, so every row gets a label.
`data_pipeline/labeling/labeling_split.csv` lists each person's row ids. Leave
the other rows in your file blank.

The question for every row: **how does the later majority treat this dissent?**

Read the passage first. If it isn't enough to decide, open the later opinion,
read the paragraphs around the passage, and write `opened opinion` in `notes`.
Judge only what the later opinion says, not what you already know about the
case.

## The 6 labels

These are the same labels and meanings as the "Labels" tab and the classifier
in `ml/treatment/classify.py`.

| Label | Use when the later majority... |
|---|---|
| `not_about_this_dissent` | isn't actually referring to this dissent (wrong case, a different opinion, or a false match) |
| `cited` | mentions the dissent without judging it, e.g. in a list of "see" citations, or for a fact, history or procedure |
| `cited_to_reject` | mentions the dissent in order to disagree with it |
| `favorable` | agrees with or praises the dissent, but its own reasoning doesn't depend on it |
| `relied_on` | uses the dissent's reasoning as one of its own reasons, WITHOUT saying the old majority was wrong |
| `adopted` | makes the dissent's position the law: says the old majority was wrong on that point (often overrules it) |

## Relied on vs adopted

First check that the later Court uses this dissent's reasoning or position. If
it doesn't, the label is neither `relied_on` nor `adopted`.

If it does, ask: **does the later Court say the original majority was wrong on
the point the dissent made?**

- **Yes:** `adopted`
- **No:** `relied_on`

Made-up examples, not from the sample:

- `relied_on`: "As Justice Doe explained in dissent, notice must come before the
  hearing. For that reason, the notice here was too late." The old case stands.
- `adopted`: "Justice Doe's dissent was right. Smith was wrong to excuse late
  notice, and it is overruled."

## Edge cases

| Situation | Label |
|---|---|
| A list of sources with no discussion | `cited` |
| Used only for a fact, history or procedure | `cited` |
| Praised, but the Court's reasoning doesn't depend on it | `favorable` |
| A case is overruled, but the Court credits a different opinion | not `adopted`; label how it treats this dissent |
| The Court criticizes the old majority, then quotes the dissent with approval | not `cited_to_reject` |
| The Court accepts only part of the dissent | `adopted` if it says the old majority was wrong on that part; otherwise label how it uses that part |
| Garbled text, and the opinion doesn't help | `not_about_this_dissent`, and write `unusable` in `notes` |
| The later opinion is a plurality, not a full majority | label as usual, and write `plurality` in `notes` |

Words like "overrule" and "adopt" can be about something else. Check what they
refer to.

**Tie-break:** if you're stuck between two labels, choose the one that comes
first here: `cited_to_reject`, `cited`, `favorable`, `relied_on`, `adopted`.
Use `not_about_this_dissent` only for a wrong match or unusable text, never to
break a tie.

## How to fill in the sheet

- `label`: pick from the dropdown. Fill in your 50 rows from `labeling_split.csv`.
- `confidence (1-3)`: 1 = guessing, 2 = fairly sure, 3 = certain
- `notes`: anything unclear, plus the notes mentioned above

## Process

1. Each of us labels our own 50 rows **separately**. Don't use AI, look at
   the classifier's answers, or compare labels until everyone is done.
2. Put all three finished files in `data_pipeline/labeling/` and run
   `agreement.py`. It measures agreement on the 25 shared rows, and prints no
   kappa until all three people have finished their 50 rows.
3. Keep the original files. Report agreement (Cohen's and Fleiss' kappa) from
   these first labels, before any discussion.
4. Discuss every disagreement and save the agreed labels in a **separate** file.
   `ml/treatment/evaluate.py` doesn't read that file yet. It uses the most common
   label and breaks ties automatically, so it needs an update before we report
   final scores.

## What to say when we report results

- The 100 rows aren't a simple random sample: 60 citation matches and 40 prose
  mentions, including a few pairs picked by hand. Report scores as results on
  this sample only, with the number of rows per label.
- Show results with and without the hand-picked pairs. Use them as examples,
  not as proof that the classifier works on new cases.
- People start with a short passage and can open the opinion. By default, the
  classifier gets a wider passage. Say so in the report.
- If anyone used the v1 rules or has seen a sample row discussed, tell the team.
  V1 used a pair from the sample as an example, so note that in the report.

# Labeling Rules: How Later Majorities Treat a Dissent

**Status:** draft for team review. Change anything, then we freeze it before labeling.

## What we label

One row of `data/vindication_hits.csv`: a later majority opinion that cites a
dissent as "(Name, J., dissenting)". Read the `context` column (about 400
characters before the citation and 200 after). If that isn't enough to decide,
open the full citing opinion and read the paragraph around the citation.

The question for every row: **how much does the later majority use this
dissent?**

## The 4 labels (lowest to highest)

| Label | Meaning | One-line test |
|---|---|---|
| **1. Cited** | Mentioned, but not endorsed. Includes citing it to describe the other view, to reject it, or in a list of sources. | Delete the citation and nothing in the majority's argument changes. |
| **2. Favorable** | Speaks well of the dissent's reasoning, but the case is decided on other grounds. | Approving words, but the reasoning carries no weight in the decision. |
| **3. Relied on** | The dissent's reasoning supports a step in the majority's argument. | Delete the citation and one step of the argument loses its support. |
| **4. Adopted** | The dissent's position becomes the Court's holding on that question, often by overruling the case the dissent was written in. | The holding *is* what the dissent argued. |

Plus one extra label, **0. Not usable**, for rows where we can't judge the
treatment: the pipeline matched the wrong dissent, the text is garbled, or it
isn't really a citation to a dissent.

## Relied on vs Adopted (the hard line)

Ask two questions in order:

1. **Is the dissent's conclusion now the Court's answer to the question the
   dissent was about?** If yes, label it **Adopted**.
2. If not: **Does the majority use the dissent's reasoning as a premise for
   its own conclusion?** If yes, label it **Relied on**.

In short: **Adopted = the dissent's answer wins. Relied on = the dissent's
reasoning helps, but on a different or narrower question.**

Signs of **Adopted**:
- The majority overrules or "abandons" the decision the dissent was written in
- It says the dissent "was right", "should have controlled" or similar
- It takes over the dissent's test or rule as the governing standard

Signs of **Relied on**:
- "As Justice X explained in dissent, ..." followed by a step the majority builds on
- The dissent's analysis is used for a different legal question than the one
  it lost on
- The earlier majority decision is still good law afterwards

**Anchor example (Adopted):** *Lawrence v. Texas* (2003) on Justice Stevens's
dissent in *Bowers v. Hardwick* (1986): "Justice Stevens' analysis, in our
view, should have been controlling in Bowers and should control here." The
Court overrules *Bowers*, so the dissent's answer wins.

## Edge cases

| Situation | Label |
|---|---|
| Dissent cited only to reject it ("we are not persuaded by the dissent in X") | **Cited**, and mark `negative = yes` |
| Praised ("thoughtful", "persuasive") but the case turns on something else | **Favorable** |
| Cited in a string of sources ("see A; B; C (X, J., dissenting)") with no discussion | **Cited** |
| Dissent's reasoning used, AND the old case is overruled on that point | **Adopted** |
| Overruling, but the majority credits a different opinion, not this dissent | Label this row by how *this* dissent is used, usually **Cited** or **Relied on** |
| Majority adopts only part of the dissent (one of several arguments) | **Adopted** if that part becomes the holding, else **Relied on** |
| Cited for a fact, the history or the procedural posture, not for its reasoning | **Cited** |
| The citing opinion is a plurality, not a true majority | Label as usual and note `plurality` in `notes` |

**Tie-break:** if you're stuck between two labels, pick the **lower** one and
write why in `notes`.

**Don't trust the cue columns.** `agree_cue` and `disagree_cue` are keyword
hints from the pipeline, not answers. Words like "overrule" or "adopt" can
appear for reasons that have nothing to do with the dissent.

## How to record a label

One row per labeled citation, in `annotation/labels_<yourname>.csv`:

| Column | What to write |
|---|---|
| `hit_id` | Row number in `vindication_hits.csv` |
| `label` | 0 to 4 |
| `negative` | yes / no (did the majority reject the dissent?) |
| `evidence` | The few words that decided it, copied from the opinion |
| `full_text` | yes if you had to open the full opinion |
| `notes` | Anything unclear |

## Process

1. **Pilot sample:** about 50 rows, half from rows with `agree_cue = True` and
   half random, so we see enough of the rare high labels.
2. **Two people** label the same 50 **separately**, without discussing them.
3. **Agreement:** compute Cohen's kappa (weighted, since the labels are
   ordered). Target: 0.6 or higher.
4. **Discuss every disagreement**, fix these rules, and record what changed.
5. If kappa is below target, repeat steps 1-4 with a new 50.
6. **Then split** the remaining rows, and keep about 10% double-labeled to
   report final agreement.

## Open questions for the team

- Should "rejected" be its own label instead of Cited + `negative = yes`?
- Is a 600-character `context` window enough, or should the pipeline save a
  longer one?
- Who are the two labelers for the pilot?

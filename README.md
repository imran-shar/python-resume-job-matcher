# Resume-to-Job Matcher (Capstone) — Day 30

Ranks job descriptions against a resume and shows, per job, the match
score plus the exact **matched and missing skills** — with only the
Python standard library. No installs, no API keys, no paid services.
The capstone of a 30-day daily AI & CS mini-projects series: it combines
TF-IDF (Days 14/27), cosine similarity (Day 18), skill/keyword matching
(Day 24) and a web app (Days 19/20 — here with the stdlib `http.server`
instead of Flask, so it runs anywhere Python does).

## How the score works

1. **TF-IDF + cosine similarity, from scratch.** The resume and every
   job (title + description) become TF-IDF vectors over unigrams and
   bigrams — sublinear term frequency, smoothed IDF, L2-normalised.
   Rare, specific words (`tensorflow`) outweigh common ones (`team`),
   and words appearing in every job count for less.
2. **Skill extraction.** A built-in vocabulary of 62 skills with
   aliases (`ml` → machine learning, `sklearn` → scikit-learn) is
   matched whole-phrase and case-insensitively, so `javascript` never
   counts as `java`, `mysql` never counts as `sql`, and `node.js`
   never counts as `javascript`.
3. **Blended match %** = 50% TF-IDF cosine + 50% skill coverage
   (matched ÷ skills the job asks for). It is a ranking score for
   comparing jobs against each other — not a hiring probability, which
   is why even the best sample match lands near 60%, not 95%.

Each result also lists the **top shared terms** — the words that
contributed most to the cosine score — so the ranking is explainable,
not a black box.

## Run it

```bash
python resume_job_matcher.py --demo                  # synthetic sample, ranked
python resume_job_matcher.py --demo --json           # same, as JSON
python resume_job_matcher.py --resume sample_resume.txt --jobs sample_jobs.json
python resume_job_matcher.py --serve --port 8000     # web page + API
# then open http://127.0.0.1:8000
```

Web API: `GET /` (page), `GET /api/health`, `GET /api/sample`, and
`POST /api/match` with `{"resume": "...", "jobs": [...]}` — omit
`jobs` to match against the 5 sample jobs. Bad input returns a JSON
`400` with the reason, never a stack trace.

## Demo result (synthetic ML-engineer resume, 17 skills detected)

| Rank | Job | Match | TF-IDF cosine | Skill coverage | Missing skills |
| --- | --- | --- | --- | --- | --- |
| 1 | Machine Learning Engineer @ DataWorks | **59.7%** | 0.338 | 86% (12/14) | pytorch, tensorflow |
| 2 | Data Analyst @ Insight Labs | 37.1% | 0.117 | 62% (5/8) | excel, power bi, tableau |
| 3 | Backend Python Developer @ CloudNine | 29.8% | 0.096 | 50% (6/12) | aws, ci/cd, django, kubernetes, postgresql, redis |
| 4 | DevOps Engineer @ InfraCore | 15.4% | 0.023 | 29% (2/7) | agile, aws, azure, ci/cd, kubernetes |
| 5 | Frontend Developer @ PixelStudio | 7.8% | 0.014 | 14% (1/7) | css, figma, html, react, seo, typescript |

The missing-skills column is the actionable part: two skills
(PyTorch/TensorFlow) separate this resume from the top job, while the
frontend role would need a near-complete retrain.

## Tests

```bash
python -m unittest -v   # 54 tests, no network
```

Covers tokenising, IDF weighting, vector normalisation, cosine edge
cases (identical/disjoint/empty, clamped to [0, 1]), skill aliases and
whole-phrase traps (java≠javascript, sql≠mysql, node.js≠js), ranking,
matched/missing skills, validation errors, the JSON payload logic,
HTML escaping, the CLI modes, and real HTTP requests against the
server on an ephemeral localhost port. One real bug caught by the
tests: the `js` alias matched inside `node.js` — fixed with a stricter
word boundary and covered by a regression test.

## Honest limits

This is **keyword/TF-IDF matching, not semantic understanding**. It
cannot tell that "built churn models" implies machine learning unless
the words appear; synonyms outside the alias list are missed; years of
experience, seniority and achievements are ignored; and keyword
stuffing can game the score. The sample resume and jobs are synthetic,
so the demo proves the pipeline ranks sensibly — it says nothing about
real hiring. Production matchers layer embeddings (semantic search),
resume section parsing and human review on top of a baseline very much
like this one; swapping the TF-IDF vectors for embedding vectors is
the natural next step, and everything downstream (ranking, skill gaps,
web API) stays the same.

## What you learn

TF-IDF and cosine similarity from scratch, alias-aware skill
extraction with regex boundaries, blending two signals into one
explainable score, and shipping the same core as a CLI, a JSON API and
a web page with zero dependencies.

# Sample data · 20 invented candidates

**Every person and company in this folder is fictional.**

| Folder | What |
|---|---|
| `candidates/` | One Markdown CV per candidate (`cand-004.md`). Two candidates also have an **outdated** CV (`cand-009-2023.md`, `cand-017-2024.md`, `status: superseded`) |
| `jobs/` | Three open positions with must-have and nice-to-have requirements |

That is 25 documents: 22 CVs for 20 candidates, and 3 job posts.

Every CV starts with a front-matter header. This is the whole header of `cand-004.md`:

```yaml
title: CV · Lina Haddad (CAND-004)
doc_id: cand-004
candidate_id: CAND-004
name: Lina Haddad
location: Haifa
years: 7
headline: Machine Learning Engineer
languages: Arabic, Hebrew, English
department: Recruiting
status: current
updated: 2026-05-15
```

The pipeline copies `doc_id`, `candidate_id`, `name`, `location`, `years`, `headline`, `status` and `updated` onto
every chunk of the CV, where the filters and the graph read them. `title`, `languages` and `department` stay on
the document. A job post has a shorter header: `title`, `doc_id`, `job_id`, `department`, `status`.

The data was written to contain the classic RAG failure modes on purpose, and the evaluation set in
`eval/questions.json` targets each one:

1. **Outdated versions**: Rania Khoury's 2024 CV says 3 years and "Data Analyst"; the current one says 5 and "ML Engineer".
2. **Answers spread over many CVs**: four people know Kubernetes, so a top-3 search can never list them all.
3. **Metadata questions**: "in Haifa with at least 5 years" is a filter, not a similarity search.
4. **Unanswerable questions**: nobody has a pilot licence; the right answer is "I don't know".

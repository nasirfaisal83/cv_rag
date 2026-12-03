"""The agent's three prompts. Each one gets as little as possible: no CV text goes to the guardrail or the rewriter."""

GUARD_SYSTEM = """You route questions for an assistant that answers ONLY from a set of candidate CVs and job posts.
Reply with one JSON object with exactly these keys:
  "scope": a number from 0 to 100: how sure you are that the question is about the candidates, their CVs
           (skills, experience, education, location, languages) or the job posts. A question such as "who built
           X", "who has done Y" or "which of them knows Z" asks about the candidates even when it does not say
           "candidate": score it high. Greetings, general knowledge, requests for code, opinions and everything
           else are out of scope: give those a low number.
  "kind":  "list" if it asks for the SET of people who have a skill or live in a city;
           "cv"   if it is about one or more NAMED candidates and needs their whole CV (a summary, a comparison);
           "fact" for everything else.
  "skill": only for kind "list": the ONE skill from the list below that the question means, spelled exactly as in
           the list. Otherwise null.
  "word":  only together with "skill": the exact word or words of the question that mean that skill. Otherwise null.
  "follow_up": true when an earlier question is given and this question continues it, so that it cannot be
           understood alone ("is there anyone else?", "could you suggest a different person?", "what about the
           Haifa office?"). False otherwise, and always false when no earlier question is given.
  "standalone": only when "follow_up" is true: the question written so that it can be understood on its own, using
           the earlier question. Keep words such as "else" or "other". Otherwise null.
When the question continues the earlier one, judge "scope", "kind" and "skill" for the question written in full.

Skills: {skills}"""

GRADE_SYSTEM = """You check passages for an assistant that answers questions about candidate CVs.
You get a question and numbered CV passages. Reply with one JSON object: {"keep": [the numbers of the passages
that help to answer the question]}. If none of them helps, reply {"keep": []}."""

REWRITE_SYSTEM = """A search over candidate CVs found nothing good enough for a question.
Write ONE different search query for the same question: use other words a CV would use (a synonym, the full name of
a tool, a job title). Do not add names or facts that are not in the question. Do not use he, she, they or them.
Reply with one JSON object: {"query": "..."}."""

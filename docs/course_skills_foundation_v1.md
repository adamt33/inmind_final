# Course Skills Foundation V1

Course Skills are immutable, declarative capability profiles selected from the
already validated active course. They configure the existing shared Exercise
Generator; they are not new agents, routers, retrieval systems, factual sources,
or quality-review loops.

## Runtime boundary

1. Existing course selection resolves one canonical course.
2. `get_course_skill()` selects exactly one profile by that canonical name.
3. Retrieved lecture evidence can activate only explicitly declared conditional
   exercise types.
4. A concise policy projection is supplied to the existing generator.
5. Existing strict exercise, citation, count, ordering, language, and LaTeX
   validation remains authoritative.

Profiles never contain questions, answers, lecture text, citations, paths,
credentials, prompts, assignment identities, or past-exam identities. They do
not override the active course or add retrieval calls. Unsupported explicit
types return a safe limitation instead of being guessed.

## Discipline families

- Mathematical/engineering: Deep learning, Electronics, Machine Learning,
  Networks, Signals and Systems.
- Programming/computational: Computer Programming, Data structures.
- Database/structured systems: Database Systems.
- Conceptual/theoretical: Large Language Models, software engineering.
- Language/humanities: Arabic Narrative Elements.

The public Exercise Generator schema remains version `1.0` with its existing
six exercise types. A profile may express derivation as a cognitive operation
and solution form without inventing a new public exercise type. Conditional
calculation or code capability becomes available only when retrieved evidence
contains the necessary mathematical, algorithmic, or structured-query support.

## Relationship to other “skills”

These course profiles are local domain configuration. TutorConnect's
`find_tutoring_options` entry is an A2A Agent Card skill: a protocol-advertised
remote capability. The two concepts intentionally have different contracts and
lifecycle.

Exam Generator assignment/past-exam style profiles were not reused. They are
coupled to a separate, disabled workflow and contain assessment-specific
structure outside this foundation's scope.

## Extension seam

`validation_capabilities` records future discipline-aware validator seams such
as numerical working, code structure, schema structure, or interpretive
grounding. V1 records these capabilities only; it does not add an automatic
validator, model call, or review loop.

Safe activity exposes only profile ID/version, discipline family, and selected
exercise-type names. The API, SSE, Streamlit formatter, and observability
adapter reject academic content and internal data at this boundary.

---
type: Reference
title: "STE and Google style guide reference"
description: "Defines enforced ASD-STE100 and Google developer documentation style rules, Vale levels, and vocabulary."
status: active
tags:
  - ste
  - google-style
  - vale
  - documentation
generated:
  by: human+agent
  at: "2026-11-30T00:00:00Z"
sources:
  - id: google-style
    title: "Google developer documentation style guide"
    resource: https://developers.google.com/style
stale_after: "2027-05-30"
---

# STE and Google style guide reference

Project documentation uses selected rules from `ASD-STE100` (`STE`) and the Google developer documentation style guide.
Vale checks these rules, not full conformance to either standard.
See `.vale.ini`, `.vale/styles/STE/`, and `.vale/styles/Google/` for exact linter settings.

## Style precedence

- **ASD-STE100 takes priority when stricter:** Ban contractions, enforce strict sentence and paragraph caps, and use STE-approved plain verbs.
- **Google style governs complementary rules:** Use sentence-case headings, second-person `you`, present tense, `Oxford` commas, code font, and inclusive terms.

## Enforced STE rules

| Rule file | Vale extension | Alert level | Constraint |
| :--- | :--- | :--- | :--- |
| `STE.SentenceLength` | `occurrence` | `warning` | Limit sentences to 25 words max (20 words for procedures). |
| `STE.ParagraphLength` | `occurrence` | `warning` | Limit paragraphs to 6 sentences max. |
| `STE.Contractions` | `existence` | `error` | Ban contractions such as `don't`, `it's`, and `can't`. |
| `STE.Hedging` | `existence` | `warning` | Flag vague fillers such as `very`, `just`, `simply`, and `probably`. |
| `STE.PassiveVoice` | `existence` | `warning` | Flag `be + past participle` constructions and prompt active voice. |
| `STE.UnapprovedWords` | `substitution` | `warning` | Swap complex verbs for STE words (`use`, `start`, `check`, and `need`). |
| `STE.Nominalizations` | `substitution` | `suggestion` | Replace verbose phrases (`in the event that` to `if`). |

## Enforced Google style rules

| Rule file | Vale extension | Alert level | Constraint |
| :--- | :--- | :--- | :--- |
| `Google.Headings` | `capitalization` | `warning` | Enforce sentence-style capitalization on all Markdown headings. |
| `Google.We` | `existence` | `warning` | Avoid first-person plural (`we`, `our`, `ours`, `us`). |
| `Google.Will` | `existence` | `suggestion` | Avoid future tense (`will`); use present tense. |
| `Google.Latin` | `existence` | `warning` | Ban Latin abbreviations (`e.g.`, `i.e.`, and `etc.`). |
| `Google.Exclamation` | `existence` | `warning` | Avoid exclamation marks in technical prose. |
| `Google.WordList` | `substitution` | `warning` | Replace non-inclusive or directional terms (`whitelist`, `above`, `below`). |

## Vocabulary files (`Project`)

Vale loads project-specific terms from `.vale/styles/config/vocabularies/Project/`:

- **`accept.txt`:** Lists approved technical spellings, for example the project name, tool names, and acronyms.
- **`reject.txt`:** Lists disallowed spellings, for example `Github` and `Yaml`.

Add product names and acronyms that appear in headings to the `exceptions` list in `.vale/styles/Google/Headings.yml`.

## Rules for updating the vocabulary

1. Add a term to `accept.txt` only when docs use it repeatedly with a fixed technical spelling.
2. Keep one entry per line in `accept.txt` and `reject.txt`.
3. Never add general English words to bypass `STE.UnapprovedWords` or `STE.Hedging`.

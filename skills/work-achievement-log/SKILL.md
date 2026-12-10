---
name: work-achievement-log
description: "Use when logging, backfilling or reporting fiscal-year achievements and the ticket evidence behind them: keeps achievements.md plus tickets.md, writes grading-ready entries automatically, and states the boundaries (no secrets, no confidential payloads, your own work only)."
version: 1.0.0
platforms: [linux, darwin, win32]
metadata:
  hermes:
    tags: [achievements, performance-review, fiscal-year, servicenow, evidence, journal]
    related_skills: [work-servicenow, confidential-data-handling]
---

# Procedure: automatic fiscal-year achievement log (grading evidence)

Set-up guide for a colleague who wants Claude to record their own impact continuously instead of
reconstructing a year of work the week before their performance review.

**What you get:** two plain-markdown files that Claude appends to *by itself* — a chronological
achievement log with a running scoreboard, and a ticket ledger — written in a style you can paste
straight into a self-assessment. One-time setup: ~10 minutes.

**Why it works better than remembering:** the detail that earns a high rating is quantified and dated
(180 accounts, 67%, 20,000 objects, 30 idle days, ticket number). That detail decays within days. Logging at
the moment of the work keeps it, and it costs nothing extra because Claude already has the numbers in
front of it when the work happens.

---

## 1. Create the files

Pick a folder inside whatever project root you already work in — e.g.
`<your-work-folder>\_objectives\FY27\`. Use your employer's fiscal year, not the calendar year
(the examples below assume a **1 July → 30 June** year, so FY27 = 2026-07-01 → 2027-06-30). New fiscal year = new folder.

```
<work-folder>\_objectives\FY27\achievements.md
<work-folder>\_objectives\FY27\tickets.md
```

### 1.1 `achievements.md` skeleton

```markdown
# FY27 achievements — <your name> (<your team>)

**Fiscal year: 1 July 2026 → 30 June 2027.** Evidence-backed running record of impact, written so
entries paste into the self-assessment with numbers and links intact.

## How this file is maintained (contract with Claude)
<paste the trigger list and entry standard from §2 here, so the rule travels with the file>

## Headline scoreboard — FY27 to date (<date>)
| Metric | FY27 to date |
|---|---|
| <the 8-12 numbers your role is actually judged on> | |

## Theme rollups (draft self-assessment paragraphs)
### T1 — <outcome theme, phrased as business impact>
<3-6 sentences: headline outcome first, then quantified detail, then honest attribution>

## Chronological log
### July 2026
**2026-07-06 — <short title>.** <what, with numbers>. *Evidence:* <path or ticket>.

## Carry-over watch list (things to convert into outcomes)
| Item | Next step | Owner |
```

Two structural choices that matter: **theme rollups** are the part you actually submit (an appraisal
form wants 4-6 paragraphs, not 40 bullets), and the **scoreboard** is what makes a reviewer take the
claim seriously. The chronological log exists to feed both.

### 1.2 `tickets.md` skeleton

```markdown
# FY27 ticket ledger — <your name>

Evaluation-facing record of every ticket I raised, drove or influenced, with **why it mattered and
what came out of it**. The live operational tracker stays <your working tracker>; this file is the
FY-scoped view and is not rewritten — states update in place, outcomes append.

## Counts — FY27 to date
| Type | Raised by me | Driven / influenced | Closed with a result |

## 1. Incidents I raised
| Date | Record | Subject | Why it mattered | State / outcome |

## 2. Requests I raised
## 3. Changes driven to implementation (raised by others)
## 4. Tracked, not mine (awareness / risk flagged)
## 5. Reusable outputs from ticket work
```

The **"why it mattered"** and **"driven / influenced"** columns are the whole point. A list of ticket
numbers proves activity; those two columns prove contribution — including on records someone else
raised, which is usually where the strongest evidence hides.

## 2. Make it automatic

Claude only does this without being asked if the instruction is loaded in **every** session. Put it in
the project instruction file at your working root — `CLAUDE.md` in `<work-folder>` (or the parent
folder you always launch from). Adjust paths and paste:

```markdown
## FY27 achievement logging (standing rule — automatic, no need to be asked)

My performance grading depends on this log. **Append to it as work happens, in the same session,
without asking permission** (these are my own personal files — the production change-authorization
rule does not apply to them).

- Log: `<work-folder>\_objectives\FY27\achievements.md`
- Ticket ledger: `<work-folder>\_objectives\FY27\tickets.md`
- Fiscal year FY27 = 2026-07-01 → 2027-06-30. FY28 starts a new folder.

**Triggers — write an entry when any of these happens in a session:**
ticket created, driven, escalated or closed · incident investigated or production defect found (even
with no ticket) · project started, milestone hit, or finished · artifact delivered (report, deck,
procedure, pattern, tool, skill) · a decision influenced (vendor/MSP/stakeholder pushback resolved
with evidence) · a method, measurement or automation improved that others reuse.

**Entry standard:** ISO date · quantified (counts, %, hours, rules, objects) · honest attribution
(what I drove vs what an engineer or vendor implemented) · evidence path or ticket number · English
only · no secrets or confidential payloads. Update the scoreboard and the relevant theme rollup when
numbers move; update ticket rows in place and append outcomes. **Never rewrite history** —
corrections are appended as dated lines. Read both files before appending so entries stay consistent
and are not duplicated.

At the end of a substantive session, state in one line what was logged.
```

If your Claude Code has persistent memory, also save the same rule as one memory file (type
`feedback`) and index it — belt and braces, so the behaviour survives working from a different root.
Everything else (hooks, scheduled tasks) is unnecessary: the instruction file is loaded on every
session start in that directory, which is exactly the trigger point you need.

**Verify it took:** in a fresh session, do one small piece of real work and see whether an entry
appears without you mentioning it. If it does not, your `CLAUDE.md` is not in the directory you
actually launch from.

## 3. Backfill the year already elapsed

Do this once, in a session with nothing else going on. Ask Claude to reconstruct from evidence rather
than from memory — the reliable sources, in order of value:

1. **Your project docs** — `PROJECT.md`-style files with progress logs and status sections. Richest
   source by far, and already quantified.
2. **Your ticket tracker file** (and the ticketing system itself, if Claude can read it).
3. **File modification times.** This is the one people forget, and it recovers the whole timeline:
   ```bash
   find . -type f -newermt 2026-06-30 -printf '%TY-%Tm-%Td %p\n' | sort
   ```
   (PowerShell equivalent: `Get-ChildItem -Recurse | Where-Object LastWriteTime -ge '2026-07-01' | Sort-Object LastWriteTime`)
   Every report, deck, script and dataset you produced appears in date order. Deliverables you had
   forgotten will surface.
4. **`git log --since`** if the work is in a repository.
5. **Last year's self-assessment** — read it for *format and objective structure*, then write the new
   entries against the same headings. This single step is what makes the log submittable rather than
   just tidy.

Tell Claude explicitly: **do not invent impact, and do not credit me with work someone else
implemented.** A self-assessment that inflates gets picked apart in the review; one that separates
"I scoped, measured and drove" from "the engineer built" survives it and reads as senior.

## 4. Entry quality — the difference between a rating band

Weak (activity):

> Worked on account cleanup. Created tickets for unused accounts. Investigated logging issue.

Strong (outcome, evidence, attribution):

> **2026-08-05 — Fleet-wide roll-up and a stricter "unused" test.** Full re-scan across all sites:
> **180 stale service accounts** found, **6 privileged accounts idle, 4 still in use**. Introduced a
> *real-use* test (a login counts only if it reached an application, not just an authentication probe)
> so monitoring noise no longer resets a 30-day removal clock. Also surfaced what is *not* working: one
> 40-account batch keeps being re-created by a deployment script. *Evidence:* `reports/2026-08-05/`.

Four habits carry most of the difference:

- **Lead with the outcome, not the task.** "Reduced X by 99%" before "created 34 tickets".
- **Log negative findings too.** "Checked the live system instead of trusting the closure note and found
  only 1 of 2 changes was done" is stronger evidence of rigour than a clean success.
- **Log influence.** Pushback you resolved with data — a rejected change that became an approved one —
  is the hardest thing to reconstruct later and the easiest to describe convincingly at the time.
- **Log the method you improved.** Anything a colleague can reuse (template, procedure, measurement
  rule) counts twice: once as delivery, once as scaling.

## 5. Maintenance

| When | Do |
|---|---|
| Every substantive session | Automatic (§2). Claude states in one line what it logged. |
| Monthly, 5 minutes | Skim the month, fix attribution, move finished carry-over items into rollups. |
| Before the review | Ask Claude to draft the self-assessment from the rollups, mapped to your objective headings. Everything is already quantified and evidenced. |
| Fiscal year end | New `_objectives/FY<nn>/` folder, update the paths in the standing rule. Keep the old folder — multi-year trends are useful at promotion time. |
| If files are shared/synced | Include `_objectives/` in your sync so the log survives a workstation rebuild. |

## 6. Boundaries — read before you start

- These are **your own personal notes about your own work**. Keep them in your personal working area,
  not on a team share, and don't put anyone else's performance in them.
- **No secrets, ever** — no API keys, passwords, tokens, cookies, session data. Reference a path or a
  ticket number instead of pasting content.
- **No confidential payloads.** Follow your employer's AI-use policy; typically: no
  trade secrets, no pre-public financials, no sensitive personal data. A log entry needs the *shape*
  of the finding and its magnitude, never the sensitive substance.
- Counts and findings about production systems are fine at this level of abstraction ("150 of 170
  servers out of sync"); full config extracts are not.
- **Review before you submit.** AI-drafted text goes into a formal HR record — read every claim and
  confirm you can defend it with the evidence path next to it.

---

Reference implementation: `<work-folder>\_objectives\FY27\` (achievements + tickets),
standing rule in `<work-folder>\CLAUDE.md`, established 2026-08-07 and backfilled to 2026-07-01.

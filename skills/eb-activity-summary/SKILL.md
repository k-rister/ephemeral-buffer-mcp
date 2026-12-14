---
name: eb-activity-summary
description: Summarize activity for the Ephemeral Buffer MCP repository, including commits, pull requests, author-scoped PR reviews, issues, Jira tickets, releases, and CI. Use for EB weekly or custom-period activity reports; do not use for implementing repository changes.
metadata:
  short-description: Summarize Ephemeral Buffer activity
---

# Ephemeral Buffer activity summary

Produce a read-only activity report for the repository in the current
workspace. The reconstructed skill is intentionally repository-specific:
`k-rister/ephemeral-buffer-mcp` (project name: Ephemeral Buffer MCP, or EB).

## Scope defaults

When the request does not specify them, use:

- audience: developer, including implementation, tests, documentation, CI,
  and release work;
- authors: all contributors to the EB repository;
- period: the previous seven days ending now, represented by canonical
  `since` and `until_exclusive` ISO 8601 UTC timestamps formatted to whole
  seconds as `YYYY-MM-DDTHH:MM:SSZ`. For a relative period, set
  `until_exclusive` to the current UTC instant rounded up to the next whole
  second and subtract the requested duration. For a custom
  `YYYY-MM-DD..YYYY-MM-DD` range, interpret the dates in the host's IANA
  timezone: set `since` to the start date's local midnight and
  `until_exclusive` to the local midnight after the end date, then convert both
  instants to UTC. Event membership is `since <= event_time < until_exclusive`.
  State the resolved timezone and UTC interval in the report.

  For Jira, determine the maximum UTC-offset transition magnitude in the Jira
  user's timezone around each boundary, widen that boundary by at least the
  offset transition plus one minute, and use a minimum pad of two hours plus
  one minute. Convert the widened UTC instants to the Jira user's timezone,
  format them as `YYYY-MM-DD HH:mm`, and use them only to build a JQL superset
  query.

If the host supports interactive questions and the user has not already
provided the scope, ask for:

1. **Audience:** User-facing changes or Developer/all changes.
2. **Authors:** All authors, the authenticated user, or a named GitHub user.
3. **Date range:** Past week, past two weeks, past month, or a custom
   `YYYY-MM-DD..YYYY-MM-DD` range.

Do not ask again when the user has already supplied an unambiguous scope.
The phrase “all EB activity” means developer/all authors unless the user says
otherwise.

## Collect the activity

First verify the repository identity from `git remote -v` or the configured
GitHub API client. Do not silently summarize a different repository. Use
read-only Git and GitHub operations:

- commits in the interval, from the local history and, when available, the
  repository commits API;
- pull requests created, merged, closed, or updated in the interval, plus
  currently open pull requests;
- pull requests reviewed in the interval when the report is scoped to one
  author; reviews are not meaningful for the all-authors scope;
- issues created, closed, or updated in the interval, plus currently open
  issues;
- releases published in the interval;
- GitHub Actions runs in the interval, grouped by workflow and conclusion;
- the current branch/worktree state when the report is generated.

For GitHub searches, use the canonical `since` and `until_exclusive` ISO 8601
UTC timestamps in immutable `created` and `merged` range qualifiers. Use
lower-bound-only `updated:>=SINCE_ISO` searches to identify candidate PRs and
issues that may have been updated or closed during the period; do not apply an
upper bound to the current-state `updated` field. Use the same canonical
timestamps for the commits and workflow APIs. Prefer bounded JSON queries and
`--jq` projections over unbounded pages. When output could be large, route it
through the repository's `ephemeral-buffer` capture/search tools and retrieve
only the relevant slices.

Some GitHub APIs and Search range qualifiers treat the upper endpoint
inclusively. Query through `until_exclusive` when needed, then remove any event
whose timestamp is not strictly earlier than `until_exclusive` during
event-level post-filtering.

Prefer the configured GitHub MCP or equivalent GitHub API client when it is
available. Apply the same pagination, result-ceiling, timestamp, and
deduplication rules through that client's capabilities. For GitHub Search,
also require equivalent `incomplete_results` metadata. Use the `gh api`
examples below as fallback query shapes only when the configured client is
unavailable or does not expose a required endpoint or completeness metadata.
Do not treat a sandboxed `gh` failure as zero activity; use the configured
client or mark the affected section unavailable.

Apply this pagination rule to every result-collecting GitHub API query and
retrieve all available pages. When using the CLI fallback, use
`gh api --paginate --slurp`, pipe the result through external `jq`, and use a
projection that returns one valid JSON document. Run these pipelines with shell
`pipefail`. The CLI fallback requires external `jq`; if it is unavailable, use
the configured GitHub MCP/client or mark the affected section unavailable.
Before collecting GitHub Search or filtered workflow-run results,
request the same query with `per_page=1` and inspect `.total_count` when that
endpoint provides it. For every GitHub Search preflight and split window, also
inspect `incomplete_results`; an incomplete result is a completeness failure
even when `total_count` is below 1,000. Retry an incomplete Search window once,
then recursively split bounded or full-history `created` ranges if it remains
incomplete. For bounded `created` or `merged` ranges, recursively split the
range into non-overlapping timestamp-aware windows when `total_count` exceeds
1,000; preserve the original start and end instants.

For lower-bound-only `updated` candidate searches, retrieve the repository's
`created_at` timestamp and partition PR or issue `created` from repository
creation through `until_exclusive`—not from the reporting interval. Recursively
split those full-history creation ranges when a window exceeds 1,000 results,
while retaining the `updated` lower bound and all other query qualifiers. For
an open-state query without a date range, partition across full-history
`created` ranges while retaining `state:open`. Deduplicate records by `node_id`
across pages and windows. If a bounded window cannot be divided further and
remains incomplete or exceeds 1,000 results, mark the affected section
unavailable rather than presenting partial results as complete. Count-only
queries use `per_page=1`, read `.total_count`, and reject an incomplete count.

Useful single-repository CLI fallback query shapes are:

```text
set -o pipefail
gh api --paginate --slurp "search/issues?q=repo:k-rister/ephemeral-buffer-mcp+type:pr+created:SINCE_ISO..UNTIL_EXCLUSIVE_ISO&per_page=100" |
  jq 'if any(.[]; .incomplete_results) then error("GitHub Search incomplete") else [.[] | .items[]] end'
gh api --paginate --slurp "search/issues?q=repo:k-rister/ephemeral-buffer-mcp+type:pr+merged:SINCE_ISO..UNTIL_EXCLUSIVE_ISO&per_page=100" |
  jq 'if any(.[]; .incomplete_results) then error("GitHub Search incomplete") else [.[] | .items[]] end'
gh api --paginate --slurp "search/issues?q=repo:k-rister/ephemeral-buffer-mcp+type:issue+created:SINCE_ISO..UNTIL_EXCLUSIVE_ISO&per_page=100" |
  jq 'if any(.[]; .incomplete_results) then error("GitHub Search incomplete") else [.[] | .items[]] end'
gh api --paginate --slurp "search/issues?q=repo:k-rister/ephemeral-buffer-mcp+type:pr+updated:>=SINCE_ISO&per_page=100" |
  jq 'if any(.[]; .incomplete_results) then error("GitHub Search incomplete") else [.[] | .items[]] end'
gh api --paginate --slurp "search/issues?q=repo:k-rister/ephemeral-buffer-mcp+type:issue+updated:>=SINCE_ISO&per_page=100" |
  jq 'if any(.[]; .incomplete_results) then error("GitHub Search incomplete") else [.[] | .items[]] end'
gh api --paginate --slurp "repos/k-rister/ephemeral-buffer-mcp/commits?since=SINCE_ISO&until=UNTIL_EXCLUSIVE_ISO&per_page=100" |
  jq '[.[] | .[]]'
gh api --paginate --slurp "repos/k-rister/ephemeral-buffer-mcp/actions/runs?actor=<user>&created=SINCE_ISO..UNTIL_EXCLUSIVE_ISO&per_page=100" |
  jq '[.[] | .workflow_runs[]]'
gh api --paginate --slurp "repos/k-rister/ephemeral-buffer-mcp/releases?per_page=100" |
  jq '[.[] | .[]]'
```

Post-filter each release’s `published_at` timestamp against the canonical
half-open interval, `since <= published_at < until_exclusive`.

For a user-scoped report, add `author:<user>` only to authored PR and issue
GitHub Search queries. Keep `author=<user>` for the commits API and
`actor=<user>` for workflow runs. Do not add the authored-work `author`
qualifier to review-candidate or completed-issue candidate searches. For an
all-authors report, omit `actor=<user>` from workflow runs.

For every workflow-runs query, preflight the same actor and `created` filters
with `per_page=1` and inspect `.total_count`. Paginate normally when the count
is at most 1,000. When it exceeds 1,000, recursively split the
`created=SINCE_ISO..UNTIL_EXCLUSIVE_ISO` range into non-overlapping timestamp-aware
windows while preserving the actor filter and original endpoints. Deduplicate
runs by `id`. If a bounded window cannot be divided further and still exceeds
1,000 results, retain at most 1,000 records and report unavoidable
ceiling-limited truncation.

**Parallel collection:** After the main session resolves the audience, author
scope, reporting interval, repository identity, and completion/user-facing
rules, use up to three read-only collector agents when a sub-agent tool is
available and the request is broad enough to benefit from parallel work:

1. **GitHub activity collector** — collect authored, merged, open,
   closed-unmerged, and updated PR candidates; issue candidates; author-scoped
   review candidates and review records; releases; and workflow runs.
2. **Jira collector** — collect scoped PERFNFV tickets and all continuation-
   backed changelog, comment, worklog, and attachment resources when a Jira
   MCP server is available.
3. **Commit evidence collector** — after the main session receives the GitHub
   activity results and confirms that merged-PR candidate discovery is
   complete, collect repository and local-history commits in the reporting
   interval plus raw commit records for every supplied merged-PR candidate.
   If candidate discovery is incomplete, this collector may still collect
   interval commits, but per-PR evidence and user-facing filtering must be
   marked incomplete.

The GitHub activity and Jira collectors may run in parallel. Launch commit
evidence as the second stage, passing the exact merged-PR candidate
identifiers and completeness metadata after deduplicating the GitHub activity
results. If no Jira MCP server is available, omit the Jira collector and still
run the GitHub activity and commit evidence stages when they are useful. Give
every collector the verified repository identity, canonical half-open interval,
author/audience scope, applicable query rules, and any required dependent
records. Each collector must return raw structured
records with source, identifier, URL, repository, title, author or assignee,
state, timestamps, labels, counts, qualifying activity types, errors, and
truncation or completeness flags. Collectors must preserve the records and
relationships needed for classification; they must not make final user-facing
or completion inclusion decisions. Collector agents must not write the report
or modify repository, GitHub, Jira, CI, or external files.

The main session must wait for both GitHub activity and commit-evidence
results before user-facing classification. It must deduplicate records by
`node_id`, event `id`, review `id`, workflow-run `id`, release `id`, commit
SHA, and Jira key; associate candidate issues with their closing PRs; classify
completion and user-facing status using the collected evidence; then build the
included merged-PR set from qualified merged candidates. The main session must
resolve boundary conflicts, synthesize themes, and write the final Markdown
and HTML reports. If collector results conflict or a collector reports an
unavailable or incomplete source, mark the affected report section
accordingly rather than choosing one partial source as complete.

For an author-scoped review section, first use GitHub Search to identify
candidate PRs:

```text
set -o pipefail
gh api --paginate --slurp "search/issues?q=repo:k-rister/ephemeral-buffer-mcp+reviewed-by:<user>+-author:<user>+type:pr+updated:>=SINCE_ISO&per_page=100" |
  jq 'if any(.[]; .incomplete_results) then error("GitHub Search incomplete") else [.[] | .items[]] end'
```

Then fetch the review records for each candidate PR:

```text
set -o pipefail
gh api --paginate --slurp "repos/k-rister/ephemeral-buffer-mcp/pulls/<pr_number>/reviews?per_page=100" |
  jq '[.[] | .[]]'
```

Filter individual reviews by reviewer login and `submitted_at` against the
canonical half-open interval. Do not use a PR `updated`
range as the review interval. Deduplicate review records by review `id`, then
collapse the surviving reviews by PR `node_id`, using the PR number as a
fallback within this repository. Count and report reviewed PRs from the
collapsed PR set, not from individual review submissions. If the candidate
search exceeds GitHub Search's 1,000-result ceiling, split the search by PR
`created` ranges from repository creation through `until_exclusive`, retaining
the `reviewed-by`, author-exclusion, and lower-bound-only `updated`
qualifiers, then apply the same per-review `submitted_at` filtering and
PR-level deduplication.

For historical PR and issue updates or closures, fetch the timeline for every
candidate returned by the lower-bound-only `updated` search:

```text
set -o pipefail
gh api --paginate --slurp "repos/k-rister/ephemeral-buffer-mcp/issues/<number>/timeline?per_page=100" |
  jq '[.[] | .[]]'
```

Also fetch issue events for every candidate:

```text
set -o pipefail
gh api --paginate --slurp "repos/k-rister/ephemeral-buffer-mcp/issues/<number>/events?per_page=100" |
  jq '[.[] | .[]]'
```

Merge records from the timeline and issue-events endpoints. Deduplicate events
by event `id`, using event type, timestamp, and actor as a fallback identity.
Include an item only when an event from either source has an event-level
timestamp such as `created_at`, `submitted_at`, or `closed_at` inside the
canonical half-open reporting interval. Include update classes such as
`base_ref_changed` that the issue-events endpoint exposes even when the
timeline endpoint does not. Identify closures from `closed` events rather than
the item's current `closed` state. Do not infer that an update occurred during
the period from the current `updated_at` timestamp alone. If either event
source is unavailable, mark the affected update or closure section incomplete
or unavailable rather than treating the other source as exhaustive.

Use `gh pr list`, `gh issue list`, or additional API queries when created,
merged, closed, and updated events need separate counts. Do not treat a failed
GitHub request as zero activity: report the affected section as unavailable
and use local evidence where possible.

If a Jira MCP server is available, include PERFNFV tickets created or updated
in the same interval. Build a superset query with `jira_since_wide` and
`jira_until_wide`, where each bound is the canonical instant widened by its
boundary-aware pad, converted to the Jira user's timezone, and formatted as
`YYYY-MM-DD HH:mm`:

```text
project = PERFNFV AND ((created >= "JIRA_SINCE_WIDE" AND created <= "JIRA_UNTIL_WIDE") OR updated >= "JIRA_SINCE_WIDE") ORDER BY updated DESC
```

Page through the Jira search results until the client reports a terminal page
or an exhausted continuation token. Follow every available continuation for
each ticket's changelog, comment, worklog, and attachment collections. If a
page or continuation fails, cannot be retrieved, or the client exposes a result
limit without a continuation, mark the affected Jira activity incomplete or
unavailable. Do not present first-page results as complete.

For an all-authors report, do not add an assignee filter. For the
authenticated user, add `AND assignee = currentUser()`. For a named author,
require an explicit Jira identity and add `AND assignee = "JIRA_IDENTITY"`;
do not infer a Jira identity from a GitHub username. If no Jira identity is
supplied for a named author, omit Jira activity and state in the limitations
section that Jira was unavailable because no identity mapping was supplied.

Evaluate each returned ticket's created and updated activity separately. Count
created activity when its immutable `created` timestamp satisfies the canonical
half-open interval.

For updates, retrieve and inspect all of these ticket resources:

- changelog field-change events;
- comments, using comment `created` and `updated` timestamps;
- worklogs, using worklog `created` and `updated` timestamps;
- attachments, using attachment creation timestamps.

Normalize each event timestamp to an absolute instant and count update activity
when any event satisfies the canonical half-open interval. Retain a ticket when
either created or update activity qualifies; do not discard update-only
candidates because their creation timestamp predates the interval. Do not use
the ticket's current latest-update timestamp as proof that an update occurred
during the period. Deduplicate retained tickets by Jira key and preserve the
qualifying activity types. If changelog, comment, worklog, or attachment access
is unavailable, mark Jira update activity incomplete or unavailable rather than
treating missing field changes as no update. Record each remaining ticket's
key, summary, status, type, and resolution date, and link it to
`https://issues.redhat.com/browse/KEY`.
Otherwise omit Jira entirely; do not warn merely because it is unavailable.

## Classify completion status

- Treat a pull request as **completed** only when it was merged during the
  reporting period.
- Treat a pull request as **ongoing** only when it is currently open.
- Treat a pull request as having a **closed-unmerged closure** when a timeline
  `closed` event falls inside the reporting interval and the PR was not already
  merged at that closure moment. Determine this from chronological timeline
  events, or by comparing the closure timestamp with `merged_at`: a missing
  `merged_at`, or a `merged_at` strictly later than the closure, means the
  closure was unmerged.
- Count unique PRs with at least one qualifying in-period closed-unmerged
  closure as `closed-unmerged PRs`. Preserve these closures even when the PR is
  later reopened, remains open, or is merged inside or outside the reporting
  period. A PR may therefore appear in both completed work and closed-unmerged
  activity when it was closed unmerged and later merged during the same period.
- Keep the pull-request-authored count separate as a creation metric.

## Interpret and filter

For developer/all reports, retain all relevant activity, identify the author
for each linked PR or issue, and keep completed and ongoing work separate
throughout the report. Include a separate closed-unmerged count and section so
PRs created before the period but closed without merging during it are not
silently dropped. Describe each closed-unmerged PR's later outcome, such as
"later reopened," "later merged," or "still closed." If the PR is currently
open, report that current state separately in ongoing work as well as the
historical closure in closed-unmerged activity.

For user-facing reports, default to completed work only; include in-progress
work only when the user explicitly asks for it. Include a change only when it
was merged during the reporting period.

Build the included merged-PR set first. A PR qualifies when it was merged
inside the canonical half-open interval, passes user-facing filtering, and, for
an author-scoped report, has a PR author matching the selected user. Collect
candidate issues closed during the interval without an issue-author filter.
Associate each candidate with its closing PR using issue timeline data, PR
descriptions, or closing references such as `Fixes #<issue>`. Include an issue
only when its closure was caused by a PR in the included merged-PR set; do not
attribute completion from issue authorship.

Count user-facing commits only when they belong to an included merged PR.
Include Jira tickets only in a completed state such as Closed, Done, or
Resolved and only when their `resolutiondate` or `resolved` instant falls
inside the canonical half-open reporting interval.

Classify user-facing changes with explicit evidence before title heuristics:

1. prefer repository or PR labels such as `user-facing`, `feature`, or `bug`;
2. then use Conventional Commit types (`feat` and `fix`) and user-impact
   language in the PR description;
3. only then use title keywords;
4. if classification remains uncertain, exclude the item and say so when the
   user asks for filtering details.

The main session must have the raw commit-evidence results before applying
this classification hierarchy. If commit evidence is unavailable for a
merged-PR candidate and that evidence could change its classification, mark
user-facing filtering incomplete rather than presenting the filtered set as
complete.

User-facing changes include new features, fixes, new tools or benchmarks,
metrics/data/API/schema changes, user-facing CLI changes, and user-facing
documentation. Exclude internal refactors, CI-only work, test-only work,
chore/maintenance changes, developer-only documentation, and internal tooling
unless they have a clear user impact.

Group related merged PRs into a small number of completed-work themes. Each
theme should explain:

1. what changed;
2. why it matters or what impact it has; and
3. optionally, how it fits a larger EB initiative.

Link every referenced pull request, issue, release, and Jira ticket. Use
nested bullets when a theme contains distinct subtopics. Do not infer intent
from a terse commit title when the linked PR or issue provides better evidence;
say when a theme is an inference. Put currently open pull requests in a
separate ongoing-work section.

## Report format

Return the report in Markdown and also write `/tmp/activity-summary.html` for
Google Docs copy/paste. The Markdown report should contain:

- a headline with repository, date range, resolved timezone, and UTC interval;
- a compact stats line covering included-PR commits in user-facing reports or
  general commits in developer reports, PRs authored, completed PRs, completed
  issues in user-facing reports, authored issues in developer reports, Jira
  tickets created or updated, releases, and CI for the selected author scope;
  include ongoing PRs and closed-unmerged PRs in developer reports, or in
  user-facing reports only when the user explicitly requested those categories;
  include reviewed PRs only in author-scoped reports;
- completed-work themes with links and concise impact descriptions;
- releases and notable operational/release events;
- commits by day or major workstream when useful, labeled as included-PR commit
  activity in user-facing reports or general commit activity in developer
  reports;
- ongoing open work and repository state; omit ongoing work from user-facing
  reports unless the user explicitly requested it;
- closed-unmerged PRs with links, in-period closure timestamps, and later
  outcomes in developer reports; omit this section from user-facing reports
  unless the user explicitly requested all activity;
- reviews with status derived from PR state and `merged_at` only in
  author-scoped reports; if a reviewed PR merged outside the reporting period,
  say so;
- Jira tickets with key, summary, status, resolution date, qualifying activity
  types, and links when Jira data is available;
- a short limitations note when any source was unavailable.

The HTML report should:

- begin with `<meta charset="UTF-8">`;
- HTML-escape all dynamic GitHub and Jira content by replacing `&`, `<`, `>`,
  and `"` with their entity references;
- restrict the report body to simple `<p>`, `<ul>`, `<li>`, `<b>`, `<br>`,
  and `<a>` elements; the required `<meta charset="UTF-8">` prolog is exempt
  from this restriction;
- use HTML entities such as `&mdash;` and `&ndash;` instead of raw special
  punctuation;
- make all GitHub and Jira references clickable;
- avoid headings, code tags, captured command output, and secrets.

The report is read-only with one expected local output artifact:
`/tmp/activity-summary.html`. Do not create GitHub issues, comments, releases,
commits, tags, or other external artifacts as part of summarization.

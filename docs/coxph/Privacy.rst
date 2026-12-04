Privacy
=======

Guards
------

The partial functions run on each data station and share only aggregated
quantities with the central aggregator. Several guards protect against the
main leakage channels of the federated design. All guards are implemented in
``v6-cox-ph/privacy_guards.py`` and applied in the same order in every
partial: parent-task check, settings load, schema check (STRONG AYA, RDF
nodes only — see below), RDF collection (STRONG AYA, when
the node carries an ``endpoint`` column), masking of unanalysed variables
(STRONG AYA), time conversion to floats and plain-covariate conversion to
floats (STRONG AYA), outcome recoding (STRONG AYA, when ``outcome_col``
carries outcome codes — see below), stratification (STRONG AYA, when
requested — see below), covariate encoding and explanatory-variable
validation (``compute_summed_z`` and ``perform_iteration``), NaN row
dropping, sample-size threshold, category threshold, the STRONG AYA
sample-size threshold, iteration-input validation
(``perform_iteration`` only), time-column preparation (binning, tail
censoring), and the risk-set guards (``perform_iteration`` only). On top of
these mandatory guards,
the node's privacy level adds the reconstruction row bound, small-count
suppression of the shared event counts, an absolute floor on the size of a
released risk set and rounding of the released aggregates (see
Configuration below); two central-side resource caps bound the size of the
run (see Resource caps below), and the reported curve time keys are
coarsened centrally (see Curve time-key coarsening below).

Deployment arrangement (STRONG AYA)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This phase of the algorithm is built for the STRONG AYA deployment
model: an **encrypted collaboration** with an **independent aggregator**
— the researcher creates the main task and assigns ``central`` to the
node of an aggregator organisation that holds no data. Two properties
make that arrangement hold:

- The data nodes' **initiator policies** decide who may send tasks to
  them. The independent aggregator is a convention, not a vantage6
  guarantee: nothing ties ``central`` to the aggregator's node, and the
  parent-task guard only refuses *direct partial invocation*. A data
  node therefore restricts ``allowed_organizations`` to the aggregator
  organisation (or admits no users it does not trust). Without that
  policy, a researcher whose organisation holds a node can run
  ``central`` there and read every partial result — the partial results
  are then encrypted for the researcher's organisation. With the policy,
  the bypass is refused at task creation and the study still runs.
- The **aggregator is a trust assumption**: its node holds the kwargs,
  every partial result and the final result in plaintext (the node writes
  the output before encrypting it, and the per-run task folders persist
  and are mounted into every algorithm container). The partials return
  only what ``central`` uses, and every released aggregate is
  thresholded and guarded, so the aggregator's exposure is to
  above-threshold aggregates — not to row-level data.

Integrity / poisoning (accepted residual)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The algorithm defends **confidentiality**, not **integrity**, against a
malicious participant: vantage6 has no secure aggregation, so a
colluding or compromised node can return well-formed but false
aggregates and bias the fit, undetectably in general. As defence in
depth against a *broken or grossly tampering* node, central rejects
structurally impossible risk-set sequences (non-negative, non-increasing
along the grid, positive first release) — explicitly not a poisoning
defence; a careful adversary can stay inside the bounds. Detection of a
careful malicious node requires secure or robust aggregation, which is
out of scope for the vanilla algorithm.

Researcher accountability (STRONG AYA)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In this deployment researchers are **vetted and accountable**, not
adversarial: task submissions must conform to the DAA (data access
agreement) appendices, the aggregator reviews the queries it decrypts,
and every result records the **provenance of the sender and the input
arguments** (who submitted the run and with which arguments), so a
released result can always be matched against its request. Stratified
analyses run under this semi-honest, audited posture.

Parent-task guard
~~~~~~~~~~~~~~~~~

Every partial calls ``ensure_spawned_by_central``. The container JWT carries
the running ``task_id``; the partial looks up that task and requires a
non-empty ``parent`` field. The vantage6 server only sets ``parent_id`` for
container-created sub-tasks, so a user task created directly (calling a
partial without going through ``central``) has ``parent = None`` and is
refused with a ``PrivacyViolation``. A failure to look up the task fails
closed with an ``AlgorithmError``. The guard is skipped (with an info log)
for the ``MockAlgorithmClient`` used in tests.

Schema check (STRONG AYA)
~~~~~~~~~~~~~~~~~~~~~~~~~

On a node whose data carries an ``endpoint`` column (an RDF node), the
request is checked against the STRONG AYA schema right after the settings
load and before the RDF collect — before any data is read and before every
threshold. The check reads the request and the schema only, never patient
data: no endpoint is queried and nothing is returned, so it may fail
before every threshold, and a refusal describes the request, never a
subpopulation of the node's data. A CSV node (no ``endpoint`` column) gets
no schema check.

Only schema codes are allowed: every name in ``time_col``, ``outcome_col``,
``expl_vars`` and ``variables_to_stratify`` must be the class of a schema
variable, ``time_col`` must be continuous, ``outcome_col`` must be
categorical and given in the mapping form, a categorical or standardised
explanatory variable must be given in the ``categories`` or ``scores`` form
(the algorithm never guesses the categories or the reference), and every
listed code must be one of the variable's codes. ``Usage.rst`` lists the
rules in full. Each failure is a ``UserInputError`` naming the variable
and the rule broken, never data.

The schema comes from the RDF library (``vantage6_strongaya_rdf``), which
only the partials import; which version a node checks against is a node
setting (``USE_REMOTE_SCHEMA``, ``SCHEMA_URL``, ``SCHEMA_TAG``), so each
station checks against the schema its own data was annotated with. Without
the settings the schema bundled with the library is used. A schema that
cannot be loaded fails the run closed (``AlgorithmError``).

Sample-size threshold
~~~~~~~~~~~~~~~~~~~~~

Each node must have strictly more than ``SAMPLE_SIZE_THRESHOLD`` rows **and**
events (default 10). A node below the threshold raises
``PrivacyThresholdViolation`` and the whole analysis stops: there is no
automatic exclusion. Researchers select the organisations explicitly via
``organization_ids``. The failing node is identifiable from the run status —
the same information today's exclusion marker used to leak — which is an
accepted consequence of failing closed.

The threshold bounds *participation*, not *reconstruction*: a node whose
entire content enters a single released risk set can be reconstructed from
the aggregates even though it passes the threshold. Each node must
therefore also have at least ``factor * k`` rows, where ``k`` is
``COXPH_MIN_RISK_SET_CHANGE`` and ``factor`` comes from the privacy level
(10 at ``standard``, 20 at ``strict``; no bound at ``minimal``) or from
``COXPH_RECONSTRUCTION_ROW_FACTOR`` when that variable is set. As with the
sample-size threshold, the warning on failure names the configured bound,
never the actual row count.

While the risk-set size floor is in effect, the admission bound
additionally requires ``3 x R`` rows, where ``R`` is the floor
(``COXPH_MIN_RISK_SET_SIZE``): a node that small would have (nearly) its
whole content inside the smallest released risk set, which the floor alone
cannot hide. A node must therefore have at least ``max(factor * k, 3 * R)``
rows. At the presets that is 150 rows at ``standard`` (``max(10 x 5,
3 x 50)``) and 300 rows at ``strict`` (``max(20 x 5, 3 x 100)``);
``minimal`` has no floor and is unchanged. Nodes below the bound are
refused the same fail-closed way as below-threshold nodes.

Stratification
~~~~~~~~~~~~~~

``variables_to_stratify`` (STRONG AYA) selects the subpopulation the run
analyses: a mapping of variable names to lists of values to keep or
``{'start', 'end'}`` ranges. The filter runs inside the shared
``prepare_node_data`` hook, after masking (the stratification variables
must survive it) and before every threshold, so the rows it removes count
against the thresholds like any other removed rows. A stratification that
isolates a handful of records therefore fails closed with
``PrivacyThresholdViolation`` on the same terms as a below-threshold node:
the sample-size threshold, the event threshold and the admission bound all
apply to the stratified rows. The same holds for the STRONG AYA
sample-size threshold on top.

Two properties are pinned at validation time. Stratification variable
names must be identifier-shaped or prefixed names such as ``ncit:C28421``
(``prefix:local``, letters, digits and underscores only), because
``apply_data_stratification`` interpolates them between backticks into a
dataframe query; anything else, a backtick above all, is rejected with
``UserInputError`` at ``central`` entry and re-validated on the node. And a
stratification variable that is not a column of the node's data raises
``UserInputError`` — the library filter would otherwise silently keep the
whole frame, fitting the model on the wrong rows.

Before the library filter runs, RDF-coded columns are brought into the
form the request uses: for a list of values, the column and the values are
both compared as prefixed names (a full IRI matches its ``ncit:`` name) or
as numbers; for a range, the column is converted to floats, so a missing
value or one that is not a number falls outside every range. The filter
itself is the library's ``apply_data_stratification``.

The model itself is unchanged: a stratified run fits the same Cox-PH model
on the stratified rows, and the released aggregates are the same shapes as
an unstratified run's. What changes is the row set they describe — so the
reconstruction exposure of the risk-set guards (see the sections below)
applies within the subpopulation, and a stratification that leaves a node
just above the threshold releases aggregates over a small group, guarded
by the same risk-set floor and jump guard as any small risk set.

Outcome codes
~~~~~~~~~~~~~

The outcome codes in ``outcome_col`` (STRONG AYA) recode an outcome column
that is coded with ontology terms, as RDF data is, to 1 (event), 0
(censored) and NaN (missing). The recoding runs inside the shared
``prepare_node_data`` hook, after masking and before stratification, in
every partial; the RDF cache holds the collected values and every partial
recodes them the same way, so all partials analyse the same rows. Rows with a ``missing`` code, or with a
code ``outcome_col`` does not list, are dropped with the other incomplete
rows and therefore count against every threshold. ``outcome_col`` is
validated with Pydantic at ``central`` entry and re-validated on the node.

A code the data holds but ``outcome_col`` does not list fails the run with
``UserInputError``, so that a mistyped code cannot silently drop all
censored rows and fit a model on the events alone. That error is raised
only **after** the native and STRONG AYA thresholds passed. Raised earlier,
it would be an oracle: a researcher could stratify down to a
below-threshold subpopulation, leave one code out of ``outcome_col``, and
tell from the error type (``UserInputError`` rather than
``PrivacyThresholdViolation``) whether that subpopulation holds the code.
After the thresholds, the error describes a subpopulation of at least
threshold size. Telling one person's code from it would take two runs on
subpopulations that differ by that person: cross-run differencing, which
falls under the audited posture of Researcher accountability above (the
result's provenance records ``outcome_col`` with the other input arguments).
The message names the outcome column only, never the codes found.

Categorical covariates
~~~~~~~~~~~~~~~~~~~~~~

A categorical covariate is encoded on the node into one 0/1 column per
non-reference category (``sex[F]`` for a variable ``sex`` with reference
``M``). Those columns are ordinary numeric covariates from there on, but
their aggregates carry category information: the ``sum`` of a 0/1 column
over the event cases is the node's number of events in that category, and
its ``agg1`` column is the number at risk in it at each event time. A
category that is small on a node is therefore visible in the released
aggregates even though no row leaves the node.

Every category of every categorical covariate — the reference category
included — must have strictly more rows and more events than
``SAMPLE_SIZE_THRESHOLD`` on each node, the same comparison the
sample-size threshold uses (``check_category_sizes``); otherwise the node
raises ``PrivacyThresholdViolation`` and the run fails closed. An empty
category fails as well: a zero is a disclosure too. The check is needed
with many-level variables, where a rare level would otherwise slip
through the node-wide threshold; researchers group rare codes into a
shared category. The same per-level check applies to every distinct score
of a scored (ordinal) entry — a scores spec is an explicit discretisation
— and, when ``COXPH_PLAIN_COVARIATE_LEVEL_LIMIT`` is set, to every
distinct value of a plain covariate within that many levels (see
Discrete-level groups above): a plain 0/1 column is a category in
everything but its spec. The error names the variable and the request-
level label or score, never a data value of a plain covariate and never a
count.

A code the spec does not list is treated as missing: the row is dropped
with the other incomplete rows. When every threshold still passes, the
run then fails with ``UserInputError`` naming the variables — but only
after every threshold passed. Raised earlier, the error would tell a
researcher whether a below-threshold node holds a code. The error names
the variables, never the codes found.

On STRONG AYA (RDF) nodes the encoding compares codes through the term
key: a code listed as a prefixed name (``ncit:C16576``) matches the full
IRI the data holds, and vice versa. The STRONG AYA missing term
(``ncit:C54031``, missing or unspecified) is always missing for
covariates, as a prefixed name or a full IRI, so a missing value is
dropped before every threshold and never reported as an unlisted code.
The encoding runs after stratification (the encoder keeps the source
column the filter uses), so the categories of a stratified run are
counted inside the stratum: stratifying on a categorical covariate
empties the categories outside the stratum, and the category threshold
fails the run. The unlisted-code error fires only after every threshold
— the native sample-size and category thresholds and the STRONG AYA
sample-size threshold — and never echoes the codes found.

Time binning
~~~~~~~~~~~~

When ``COXPH_TIME_BIN_WIDTH`` is set to a positive value, event times are
coarsened to a regular grid ``floor(t / w) * w`` before anything else, so
event times, ``z_sum`` and risk sets are all on the same grid. Binning is
disabled by default: it is the node administrator's choice, and it should
be enabled when exact event dates are sensitive (a coarse grid cannot be
reversed to an exact date).

Tail (administrative) censoring
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With ``k = COXPH_MIN_RISK_SET_CHANGE`` (default 5), rows with ``time > t_cut``
— where ``t_cut`` is the k-th largest time on the node — are administratively
censored (``time := t_cut`` and, where the outcome column is available,
``event := 0``). This guarantees ``|R(t)| >= k`` for every non-empty shared
risk set. Setting ``k <= 1`` disables tail censoring and the whole
risk-set guard family — the jump guard and the size floor below (used by
exactness tests).

Risk-set jump guard
~~~~~~~~~~~~~~~~~~~

In ``perform_iteration``, walking the requested time grid, if moving from
``t_i`` to ``t_{i+1}`` would remove fewer than ``k`` (but more than zero)
individuals from the node's risk set, the node keeps using ``R(t_i)``
("hold"). Consecutive shared aggregates therefore differ by 0 or by at
least ``k`` individuals.

Discrete-level groups
~~~~~~~~~~~~~~~~~~~~~

The jump guard alone does not stop single-leaver recovery when a covariate
takes few distinct values. A 0/1 column is the worst case: differencing
the released ``S1`` between two grid points gives the number of leavers in
the window with the value 1, and if that number is 1, the ``S2``
cross-term difference with any other covariate is exactly that one
leaver's value of the other covariate — individual-level information from
a window that still covers ``k`` or more rows. The same applies to every
distinct score of a ``scores`` spec (``{"rare_code": 1, "other": 0}``
turns any categorical into an unguarded indicator) and to every distinct
value of a plain covariate below a configured number of levels.

The guard therefore extends the same hold to every *discrete level* of
the model's covariates (``discrete_level_groups``): every category of a
categorical covariate (reference included), every distinct score of a
scored entry, and — when ``COXPH_PLAIN_COVARIATE_LEVEL_LIMIT`` is set —
every distinct value of a plain covariate with at most that many distinct
values. While any level (or its complement) has fewer than ``k`` members
leaving since the held point — or fewer than the floor at risk — the grid
point is held, exactly as for the whole node. The level sizes are also
checked by ``check_category_sizes`` (below), so a level too small to
release is refused outright. At ``minimal`` the plain-covariate limit is
off (scored levels are always guarded); at ``standard`` it is 10, at
``strict`` 25.

**Residual risk:** the overlap of two discrete levels (the ``S2[a, b]``
cross-term at ``beta = 0``) can still show a count of 1 inside a released
window — a smaller attribute disclosure of the joint membership of two
levels. Guarding every pair of levels would hold most of the grid; the
residual is accepted and recorded here.

Risk-set size floor
~~~~~~~~~~~~~~~~~~~

The jump guard bounds how fast the shared risk-set aggregates may change,
not how small a released risk set may be. ``COXPH_MIN_RISK_SET_SIZE`` (the
privacy level's ``min_risk_set_size``: off at ``minimal``, 50 at
``standard``, 100 at ``strict`` — the reconstruction bound ``factor * k``)
sets an absolute floor: while fewer than that many individuals are at risk
at a grid point, the node holds the last released aggregates instead of
releasing a smaller risk set (the same hold pattern as the jump guard; no
truncation). The tail of the grid is then reported at the last released
set, which makes the estimates approximate there. The floor belongs to
the risk-set guard family: ``k <= 1`` disables it together with the jump
guard, and the first grid point is always released whatever its size.

Held-event fraction
~~~~~~~~~~~~~~~~~~~

The jump guard and the size floor hold the last released aggregates while
the true risk set shrinks below the release conditions. A run whose fit is
dominated by held risk sets is attenuated towards zero yet still reports
``converged``. Central therefore measures, per node, the share of the
node's events scored against a held (unchanged) risk set: a grid point
beyond the first is held when the released risk set is still equal to the
first release — the true risk set strictly decreases at every event time
(the event rows leave it), so a released set still equal to the first
release at a later event time is necessarily stale. The maximum across
nodes is reported as ``privacy_guards.max_held_event_fraction``.

Above 0.25 a warning is appended: the estimates may be dominated by held
risk sets. Above the cap ``COXPH_MAX_HELD_EVENT_FRACTION`` (float in
(0, 1], default 0.5, read centrally; an empty string disables the abort)
central raises ``UserInputError`` before the fit continues: the message
names the configured cap, the measured maximum and the remedies — larger
nodes, lowering the risk-set guards by policy (``COXPH_MIN_RISK_SET_CHANGE``,
``COXPH_MIN_RISK_SET_SIZE``), or running at the ``minimal`` level for
validation.

Small-count time suppression
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``compute_summed_z`` shares per-time event counts, and central builds the
event-time grid for the whole run from them. A per-time count of 1
identifies a singleton: an event at that exact time belongs to a single
individual. Per-time event counts below the level's minimum
(``COXPH_MIN_TIME_EVENT_COUNT``: 2 at ``standard``, 5 at ``strict``) are
therefore merged into the *following* event time (small-cell suppression).
The events are tied at the later time, never dropped, so the total number
of events is unchanged. The suppression applies to the ``times`` payload of
``compute_summed_z`` and therefore to the event-time grid the whole run
uses, including the keys of the returned ``baseline_cumulative_hazard``
and ``survival_curves``.

``perform_iteration`` applies the same merge to the node's rows: the event
rows' times are moved up to their merged time (censored rows keep their
time), so the risk sets match the shared grid and the partial likelihood
is consistent with the suppressed counts. The move applies whenever the
minimum per-time event count is above 1, whatever the risk-set guards; the
tail censoring runs first, so a merged time never exceeds the cut-off.
The analysed rows and the total number of events are unchanged.

With high-precision event times most per-time counts are singletons and
the grid coarsens substantially; the model stays valid but the estimates
shift. Combine the suppression with ``COXPH_TIME_BIN_WIDTH`` when the
remaining grid is still too fine.

Aggregate rounding
~~~~~~~~~~~~~~~~~~

The risk-set sums ``S0``/``S1``/``S2`` released by ``perform_iteration`` are
rounded to the configured number of significant figures
(``COXPH_AGGREGATE_SIG_FIGS``: 6 at ``standard``, 4 at ``strict``; an empty
string disables rounding). This is deterministic quantisation, not noise:
it defeats exact reconstruction of values from the aggregates, but the
values are recoverable to the rounding precision. The rounding is
consistent with the existing two-significant-figure rounding of the pooled
centre and scale. Lowering the number of significant figures trades
accuracy for privacy.

The released aggregates are additionally quantised to float32 precision
(about 7 significant figures) at serialisation — always on, applied after
the configured rounding. A bare float32 cast would serialise to a longer
float64 representation, so the payload cut comes from decimal
quantisation. Where the configured rounding is coarser (``standard`` 6,
``strict`` 4) the quantisation is a no-op; at ``minimal`` it is the only
precision limit on the wire. Central accounts for the effective released
precision when it judges whether a log-likelihood change is real.

Curve time-key coarsening
~~~~~~~~~~~~~~~~~~~~~~~~~

``baseline_cumulative_hazard`` and ``survival_curves`` are keyed by the
pooled event times. Those keys are rounded to
``COXPH_CURVE_TIME_SIG_FIGS`` significant figures (default 6, read
centrally; an empty string reports the exact event times). The event-time
grid itself and the hazard values are unaffected; when rounding merges
nearby times into one key, the value at the largest original time is
kept, consistent with the small-count time suppression.

When the coarsening is on (the default), the reported times are rounded:
nearby event times merge into a single curve step, so the exact event
times are not all visible on the curves. When it is off (an empty
``COXPH_CURVE_TIME_SIG_FIGS``), the curves are keyed by the exact event
times. Note that the ``times`` payload of ``compute_summed_z`` carries
the node's (small-count-suppressed) event times exactly either way.

What the coarsening protects depends on where the aggregator runs. When
the aggregator is inside the task-sending organisation — the default
vantage6 deployment, where ``central`` runs on the researcher's own node —
the researcher can read the sub-task results, so the exact times in the
``compute_summed_z`` payloads are visible regardless of the curve
coarsening; the coarsening then bounds only what the *reported output*
reveals. When the aggregator is a separate organisation and the partials'
inputs and outputs are encrypted end-to-end against that organisation's
key, the researcher never sees the per-node aggregates; the curves are
then the only time surface in the result, and the coarsening is what
bounds the time precision of the final output.

Resource caps
~~~~~~~~~~~~~

Two central-side caps bound the compute loop and the per-node, per-round
result payload, which grows with the grid length ``T`` and with the square
of the number of covariates ``p``:

- ``COXPH_MAX_COVARIATES`` (int, default 20): central rejects a model with
  more explanatory variables.
- ``COXPH_MAX_GRID_POINTS`` (int, default 1000): central rejects a run
  whose pooled event-time grid is longer. The error names the cap and the
  remedies — enable ``COXPH_TIME_BIN_WIDTH``, or select fewer
  organisations — but never the actual grid length.

Binning the event times and running single-organisation tasks reduce the
payload further.

Logging
~~~~~~~

The algorithm container log is returned to the server with the run and can
be read by the researcher. Partials therefore log status only: never data
values, and never counts. A failed sample-size check names the configured
threshold but not the number of rows or events the node actually has.
Validation errors are re-raised without the original Pydantic message —
the chained message used to embed the offending input — and unexpected
errors inside a partial surface as an ``AlgorithmError`` naming only the
exception type.

Configuration
~~~~~~~~~~~~~

All settings are read from node ``algorithm_env`` variables via
``get_env_var``:

=================================== =========== ============
Variable                            Type        Default
=================================== =========== ============
``SAMPLE_SIZE_THRESHOLD``           int         10
``COXPH_TIME_BIN_WIDTH``            float       (disabled)
``COXPH_MIN_RISK_SET_CHANGE``       int         5
``COXPH_PRIVACY_LEVEL``             string      ``standard``
``COXPH_RECONSTRUCTION_ROW_FACTOR`` int         (preset)
``COXPH_MIN_TIME_EVENT_COUNT``      int         (preset)
``COXPH_AGGREGATE_SIG_FIGS``        int         (preset)
``COXPH_MIN_RISK_SET_SIZE``         int         (preset)
``COXPH_PLAIN_COVARIATE_LEVEL_LIMIT`` int       (preset)
``COXPH_MAX_COVARIATES``            int         20
``COXPH_MAX_GRID_POINTS``           int         1000
``COXPH_CURVE_TIME_SIG_FIGS``       int         6
``COXPH_MAX_HELD_EVENT_FRACTION``   float       0.5
=================================== =========== ============

``COXPH_PRIVACY_LEVEL`` is the primary variable: the one variable a node
administrator sets to choose the hardening level. The level presets the
five hardening settings:

============ ========== ================ ========= ================== =================
Level        Row factor Min. time events Sig. figs Min. risk-set size Plain level limit
============ ========== ================ ========= ================== =================
``minimal``  off        off              off       off                off
``standard`` 10         2                6         50                 10
``strict``   20         5                4         100                25
============ ========== ================ ========= ================== =================

``minimal`` applies only the mandatory guards (sample-size threshold,
``k``, tail censoring, jump guard, the category and scored-level checks);
it is meant for validation studies, not for sensitive data. Five advanced
overrides each beat the level preset when set:
``COXPH_RECONSTRUCTION_ROW_FACTOR`` (int, at least 1),
``COXPH_MIN_TIME_EVENT_COUNT`` (int, at least 1),
``COXPH_AGGREGATE_SIG_FIGS`` (int, at least 1; an empty string disables
rounding), ``COXPH_MIN_RISK_SET_SIZE`` (int, at least 1; an empty string
disables the floor) and ``COXPH_PLAIN_COVARIATE_LEVEL_LIMIT`` (int, at
least 2; an empty string disables it — a plain covariate is then treated
as continuous and its levels are not guarded, which re-opens the
single-leaver recovery of Discrete-level groups). Precedence is: an
explicitly set variable beats the level preset, which beats the built-in
default. A node administrator
normally sets nothing — the default ``standard`` level applies. The two
caps, ``COXPH_CURVE_TIME_SIG_FIGS`` and ``COXPH_MAX_HELD_EVENT_FRACTION``
are central-side; see Resource caps, Curve time-key coarsening and
Held-event fraction above.

Trusted-aggregator deployments and the ``minimal`` level (STRONG AYA)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In the STRONG AYA deployment model the ``central`` aggregator runs on an
independent, data-less aggregator organisation whose private key exists only
on its node (the organisation has no members), every data node lists only
that aggregator in ``allowed_organizations``, and the collaboration is
encrypted end to end. Sub-task results are then encrypted for the aggregator
organisation, so a researcher who is not a member of it can read only the
final result — never the per-time partials — and cannot call a partial
directly on a data node. The readers of the sensitive partial aggregates are
exactly the trusted aggregator, and in that deployment
``COXPH_PRIVACY_LEVEL=minimal`` is an acceptable choice even for sensitive
data. The choice holds only while all three preconditions hold; record them
in the collaboration's policy.

Still in effect at ``minimal`` (level-independent guards):
``SAMPLE_SIZE_THRESHOLD``, the jump guard ``k`` on total risk-set changes
and tail censoring, the per-category and per-scored-level checks (including
every scored level at every privacy level), the STRONG AYA
``apply_sample_size_threshold``, the central resource caps and
``safe_log``. The plain-covariate level limit is the only discrete-level
guard that ``minimal`` switches off.

Accepted residuals at ``minimal``: no protection against a compromise of the
aggregator node or its key — a plain 0/1 covariate is then unguarded
(single-leaver recovery) and there is no reconstruction row bound, risk-set
floor or aggregate rounding beyond the float32 wire quantisation
(``standard``/``strict`` are the levels that bound what even the aggregator
can reconstruct); and event times still reach the researcher through the
final result's curve keys (``COXPH_CURVE_TIME_SIG_FIGS``, default 6) — for
AYA data set ``COXPH_TIME_BIN_WIDTH`` and/or a lower curve-time precision
even at ``minimal``. Keep ``share_algorithm_logs`` off.

``COXPH_MIN_RISK_SET_CHANGE`` must be at least 1, and
``SAMPLE_SIZE_THRESHOLD + 1`` must be greater than or equal to it;
otherwise the node raises ``UserInputError`` at start-up. This prevents
a configuration where a node passes the sample-size threshold but has
too few rows for tail censoring to guarantee risk sets of size ``k``.

The parent-task guard fails closed: a client without a decodable
container token (that is not a ``MockAlgorithmClient``) raises
``AlgorithmError`` rather than silently skipping the check.

Rows with NaN in ``time_col``, ``outcome_col`` or any model term are
dropped before the sample-size threshold is checked, so thresholds apply
to the analysed rows. Explanatory variables are validated on the node:
categorical and scored entries are encoded into numeric model-term
columns first, each source column must exist, must not overlap
``time_col``/``outcome_col``, and every model term must be numeric. The
input model ``CoxPHInput`` rejects duplicate explanatory variables, a
``time_col`` equal to ``outcome_col``, and explanatory variables naming
the time or outcome columns. Central validates ``organization_ids``
against the collaboration and rejects unknown identifiers with a
``UserInputError`` before dispatching any sub-task.

Guard-effect summary
~~~~~~~~~~~~~~~~~~~~

The result carries a ``privacy_guards`` object: an aggregate summary of the
guards that were active (configuration, not data; there is no per-node
breakdown). It reports the maximum ``k`` any node used, whether time
binning was on, the maximum minimum time event count across nodes, the
maximum configured risk-set size floor across nodes (``None`` when no node
configured one; the floor only takes effect when ``k > 1``) and the
maximum held-event fraction across nodes (see Held-event fraction above).
A warning is appended when any of these is active, because the estimates
are then approximate; a further warning is appended when the held-event
fraction exceeds 0.25.

Data sharing
------------

Each data station shares, with the central aggregator only:

- the sum of each explanatory variable over the event cases, the matching sum
  of squares (used to derive the pooled covariate spread), the node's privacy
  settings (configuration, not data), and per-time event counts computed
  from the same NaN-dropped, censored DataFrame (``compute_summed_z``). The
  event counts are used by the aggregator to build the event-time grid that
  is consistent with ``z_sum`` and the risk sets; the per-time event counts
  are small-count-suppressed before they leave the node (see above). The
  sum of squares is a new aggregate leaving the node; it enjoys the same
  sample-size threshold protection as ``z_sum``;
- per event time ``t``, the risk-set sums ``S0(t) = sum exp(beta . X)``,
  ``S1(t) = sum X * exp(beta . X)`` and ``S2(t) = sum X X^T exp(beta . X)``
  (``perform_iteration``), computed on the standardised covariates
  ``(x - centre) / scale``. The pooled centre and scale are shared with every
  node in every iteration, rounded to two significant figures: a node
  therefore learns a coarse pooled event-case covariate mean and standard
  deviation, and nothing about any other individual node. The released
  risk-set sums are rounded to the configured number of significant figures
  (see above).

Two directions of sharing exist and both must be assumed visible to the
researcher that ran ``central``:

- **Node → central.** The pooled event-time grid is sent to *every* node in
  every iteration (``unique_time_events``): every node therefore learns the
  pooled, binned event times of the collaboration. Bin times
  (``COXPH_TIME_BIN_WIDTH``) when that is too much detail.
- **Sub-task results.** The sub-tasks are created under the researcher's
  identity and their results are retrievable from the server (the vantage6
  permission checks operate at the server). Every partial must therefore
  treat its entire return value as visible to the researcher — the sample
  contents below are all aggregates over at least ``k`` individuals.
- **Survival curves.** ``baseline_cumulative_hazard`` and
  ``survival_curves`` are computed centrally from the pooled event counts
  and risk-set sums that the researcher already sees; no new partial runs
  and no new data leaves a node. What the curve reveals is, per grid time,
  the pooled event count over the risk-set sum — information the shared
  aggregates already contained. The tail censoring and the risk-set guards
  carry through: every non-empty risk set behind a curve step covers at
  least ``k`` individuals on every node, and the curve time keys are
  coarsened to ``COXPH_CURVE_TIME_SIG_FIGS`` significant figures (see
  Curve time-key coarsening above).

Aggregated model coefficients are shared with the data stations by the
central aggregator during the iteration process.

Vulnerabilities to known attacks
--------------------------------

.. Differencing / reconstruction / DLG

.. _mitigated-warning:

**Reconstruction — mitigated.**
The partials no longer return row-level data or exact per-event-time sums
that allow record reconstruction by differencing. Per-event-time risk-set
sums are shared, but the jump guard, the size floor and tail censoring
ensure every shared, non-empty risk set covers at least ``k`` individuals
and consecutive aggregates differ by 0 or by at least ``k``.
**Residual risk:** an aggregator that collects the released sums over the
smallest shared risk set across several ``beta`` values obtains an exact
equation system over that group's covariate values. The guards — a larger
``k``, the reconstruction row bound, the risk-set size floor, coarser event
times and rounded, float32-precision aggregates — raise the cost of
solving that system but cannot eliminate it. Differential privacy on the
released aggregates, or secure aggregation, is the complete fix and is
planned for a future release.

**Differencing — mitigated.**
The risk-set jump guard prevents an aggregator from differencing consecutive
shared aggregates to isolate fewer than ``k`` records, and the discrete-level
groups (above) extend the same hold to every category, scored level and
low-cardinality plain-covariate value, so a 0/1 column can no longer isolate
a single leaver through the ``S1``/``S2`` differences. **Residual risks:**
the ``S2[a, b]`` cross-term of two discrete levels can still show a count of
1 inside a released window (a smaller joint-membership disclosure, recorded
under Discrete-level groups); and a data-station manager who changes the
dataset between tasks could still difference across runs — data-station
managers should not be allowed to run tasks directly.

**Deep Leakage from Gradients (DLG) — mitigated.**
The shared ``S0/S1/S2`` aggregates are sums over risk sets of at least
``k`` individuals, not per-record gradients. DLG-style reconstruction from
these aggregates recovers groups rather than individuals — with the
discrete-level holds above, no discrete level of a covariate can be
separated out below ``k`` either. The central aggregator should nonetheless
be treated as a trusted party until differential privacy or secure
aggregation is in place (see the residual risk under Reconstruction
above).

**Generative Adversarial Networks (GAN) — low risk.**
Synthetic data can statistically reproduce the data underlying the model,
but without the sensitive attributes an adversary cannot assess the
authenticity of recovered records.

**Model Inversion — low risk.**
Model predictions can be used to infer an individual's outcome, but without
the sensitive information the adversary cannot verify the inference.

**Watermark Attack — to be determined.**

Accepted low-severity findings (external review)
------------------------------------------------

The following were accepted (not fixed) in the external security review;
they are recorded here as known, accepted risks:

- **Exact event times are visible** (low): ``compute_summed_z`` returns
  per-time event counts with a minimum of only ``COXPH_MIN_TIME_EVENT_COUNT``
  (2 at ``standard``) and ``COXPH_TIME_BIN_WIDTH`` is off by default, so
  exact event times of small groups can be seen. For STRONG AYA data a node
  administrator should enable binning or raise the minimum count.
- **The container runs as root** (low): the Dockerfile sets no ``USER``.
  Accepted because the algorithm server manages the container lifecycle;
  a non-root user is a hardening candidate.
- **The RDF cache is plaintext CSV in the run's temporary volume** (low):
  documented behaviour of ``collect_or_load_rdf``; the volume is the run's
  own, readable only by the node's container.
- **The image build is not fully verifiable** (medium, accepted): the two
  STRONG AYA libraries install from mutable git tags (the SHAs are pinned
  in ``requirements-lock.txt`` but nothing installs with
  ``--require-hashes``), and there is no image signing, provenance or SBOM.
  All workflow actions are pinned by commit SHA (including
  ``release.yaml``); hash-pinned installs and an SBOM are future hardening.

Choosing thresholds per analysis type
-------------------------------------

The guards scale with the analysis type, in three tiers:

- **Descriptive statistics** may run at the base sample-size threshold:
  every output covers all rows of the node.
- **Survival modelling**, such as this algorithm, requires the
  reconstruction row bound in addition: the released risk-set sums cover
  groups of rows, not all rows.
- **Gradient-iterative modelling** — regression with iterates, clustering,
  deep learning — needs differential privacy or secure aggregation from
  the start; a threshold alone is not a mitigation there.

``COXPH_PRIVACY_LEVEL`` tunes within this algorithm's tier. Which analyses
may run at which node sizes is collaboration policy, owned by the project
privacy officer. Note that fail-closed threshold failures identify the
refusing node at any tier.

For reference
-------------

- **Reconstruction**: an adversary tries to reconstruct the original dataset
  from shared model parameters.
- **Differencing**: an adversary infers information about a specific data
  point by comparing outputs with and without it.
- **Deep Leakage from Gradients (DLG)**: an adversary infers training data
  from shared gradient updates.
- **GAN**: synthetic data statistically similar to the original data.
- **Model Inversion**: inferring input data given model output.
- **Watermark Attack**: embedding a watermark in a model to identify the
  data it was trained on.

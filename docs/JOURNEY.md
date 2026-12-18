# How the semiconductor agent developed

| Stage | Question | Outcome | Next decision |
|---|---|---|---|
| 1. Data (April 3, 2026) | Which public data is close to a real fab? | SECOM: 1,567 runs, 590 anonymised sensors, pass or fail labels | Detect unusual runs |
| 2. Detection | How to watch 590 sensors at once? | Isolation Forest on standardised sensors, 5 % flagged | Add context for the flags |
| 3. Knowledge | Where does domain context come from? | An IEEE Access paper parsed with Document Parse, three example incident cases matched by embedding | Let the LLM write the report |
| 4. Report (April 3 to 4) | Can the agent draft an engineer's report? | Solar Pro report with cause, risk level and actions; Streamlit dashboard | Publish |
| 5. Evaluation (December 2026) | Is the report grounded? | 13 of 79 flagged runs failed; score ROC-AUC 0.537; case match fixed by the template; LLM sees no sensor values | Calibrate on labels, pass sensor contributions, real cases |

## 1. Choosing SECOM

Most public manufacturing datasets are either simulated or have no outcome.
SECOM comes from a real semiconductor line and says which runs failed the line test, which makes it possible, in principle, to check an anomaly detector against what actually happened.
Its sensors are anonymised, which turned out to matter more than expected (stage 5).

## 2. Detection

With 590 sensors, per-sensor limits would raise hundreds of alarms.
An Isolation Forest on standardised readings scores each run as a whole, and the contamination setting fixes the share of flagged runs at 5 %.
The dashboard exposes that setting as a sensitivity slider.

## 3. Bringing in knowledge

The agent should explain flags, not only list them.
Two sources were added: a CC BY 4.0 paper on anomaly detection in semiconductor manufacturing, parsed with Upstage Document Parse, and a small set of past incident cases matched by embedding similarity.
For a first version the cases were three written examples, and the paper's first 3,000 characters stood in for retrieval.

## 4. The report

Solar Pro receives the detection summary, the matched case and the paper excerpt and writes a cause, a risk level and three actions.
The sample report in the repository reads like an engineer's note: high risk, a likely equipment instability, hold the lot and run preventive maintenance.

## 5. Checking the evidence

For this write-up I compared the flags with SECOM's labels.
Only 13 of the 79 flagged runs had failed, 91 of 104 failures were never flagged, and the anomaly score ranked failures barely better than chance, while a supervised forest on the same sensors reached ROC-AUC 0.746.
Reading the chain again showed why the report still sounded sure: the case search always matches the same case because the query is a fixed sentence, the yield figures in that case are written examples, and the LLM never receives a single sensor value, so its causes come from general knowledge about fabs.
The next version has to start from the labels and from the sensors that drive each flag, and let the report say what the data cannot tell.

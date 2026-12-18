<div align="center">

# 🏭 Semiconductor Anomaly Agent

### An agent that notices unusual fab runs, looks up the literature and drafts the engineer's report

<img src="https://img.shields.io/badge/Dataset-SECOM-334155?style=for-the-badge" alt="Dataset SECOM"> <img src="https://img.shields.io/badge/Upstage-Solar%20Pro-7C3AED?style=for-the-badge" alt="Upstage Solar Pro"> <img src="https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit dashboard"> <img src="https://img.shields.io/badge/scikit--learn-Isolation%20Forest-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn Isolation Forest">

[Journey](docs/JOURNEY.md)

</div>

| 🎯 Problem | 🛠️ What I built | 📈 Result |
|:--|:--|:--|
| Equipment trouble shows up as drift across hundreds of sensors, and engineers spend hours deciding whether it matters | A four-skill agent: Isolation Forest on 590 sensors, paper parsing and case search, a Solar report, and a dashboard | Flagged runs fail **2.5x** more often than average (13 of 79)<br>But the anomaly score barely ranks failures: ROC-AUC **0.537** vs **0.746** supervised |

| | |
|---|---|
| Context | Personal project during the Upstage AI Ambassador programme (2nd cohort), April 2026 |
| My role | Everything: skills, agent flow, dashboard |
| Stack | Python, scikit-learn, Streamlit, Plotly, Upstage Document Parse, Embeddings and Solar Pro |

## 📌 Overview

An agent that reads sensor data from a semiconductor production line, flags unusual runs, looks up a similar past case and domain knowledge from a research paper, and asks Upstage Solar to write a root-cause report with recommended actions.
It runs as four skills (detect, retrieve, analyse, report) from the command line or a Streamlit dashboard, on the public SECOM dataset (1,567 production runs, 590 sensor readings each, with pass or fail labels).

The agent's report sounds confident, so this README checks what it rests on.
Of the 79 runs the agent flags, **13 actually failed** (precision 16.5 %, 2.5 times the base rate), and **91 of the 104 failed runs are never flagged**.
As a ranking of failures, the anomaly score is close to random (ROC-AUC **0.537**), while a simple supervised model on the same sensors reaches 0.746.

## 💡 Why this exists

> 🌡️ *A dozen of 590 sensors are creeping up at once. Is a chamber about to fail, or is this an ordinary Tuesday?*

In a fab, an equipment problem shows up first as drift across many sensors, and engineers spend their time deciding whether the drift matters and what to do about it.

I wanted to see how far an agent could carry that loop: **notice unusual runs, bring in what the literature and past incidents say, and draft the report an engineer would write**. SECOM was the natural test bed: real fab data, 1,567 runs, 590 sensors, with real pass or fail outcomes the agent never sees.

**The question:** does "unusual" point at "failed", and does the report rest on evidence?

## 🏗️ Architecture

```mermaid
%%{init: {"htmlLabels": false}}%%
flowchart LR
    S[("🧪 SECOM<br/>1,567 runs x 590 sensors")]:::store --> K1["🌲 Skill 1<br/>Isolation Forest flags 5 %"]:::ai
    PDF(["📑 IEEE Access paper"]):::input --> K2A["📖 Skill 2<br/>Document Parse"]:::ai
    K1 --> K2B["🔎 Skill 2<br/>embed and match past cases"]:::ai
    K2A & K2B --> K3["✍️ Skill 3<br/>Solar Pro: cause, risk, actions"]:::ai
    K3 --> K4["📋 Skill 4<br/>engineer's report"]:::out
    K4 --> D["📊 Streamlit dashboard"]:::out
    classDef input fill:#FFF3E0,stroke:#FB8C00,stroke-width:2px,color:#E65100
    classDef ai fill:#EDE7F6,stroke:#7E57C2,stroke-width:2px,color:#4527A0
    classDef rule fill:#E8F5E9,stroke:#43A047,stroke-width:2px,color:#1B5E20
    classDef store fill:#E3F2FD,stroke:#1E88E5,stroke-width:2px,color:#0D47A1
    classDef out fill:#FCE4EC,stroke:#D81B60,stroke-width:2px,color:#880E4F
    classDef warn fill:#FFEBEE,stroke:#E53935,stroke-width:2px,color:#B71C1C
    classDef hw fill:#ECEFF1,stroke:#546E7A,stroke-width:2px,color:#263238
```

## 🧭 Design decisions

| Decision | Alternative we rejected | Why |
|---|---|---|
| Isolation Forest over all 590 standardised sensors | Per-sensor control limits | Hundreds of sensors; a multivariate detector catches combinations that single limits miss |
| Agent as four explicit skills | One LLM call with everything | Each step can be run, inspected and replaced on its own |
| Paper parsed with Upstage Document Parse | Copy text by hand | The PDF has two-column layout and tables; the parser keeps reading order |
| Similar-case search by embedding | Keyword match | Incident descriptions are written in free text |
| LLM writes the report from the detection summary, the matched case and the paper | Template report | Engineers need a readable draft with actions, not a table |

## 🚀 Quick start

    pip install -r requirements.txt
    python download_data.py                 # SECOM from the UCI repository into data/
    echo UPSTAGE_API_KEY=... > .env         # your own key; .env is git-ignored
    python main.py                          # full agent run, writes report_<timestamp>.txt
    streamlit run dashboard.py              # interactive version
    python eval/flags_vs_failures.py        # evaluation below, no API key needed

## 📊 Evaluation

> [!IMPORTANT]
> Checked against SECOM's real outcomes, which the agent never uses: flagged runs fail **2.5x** more often, but the score as a whole barely ranks failures (ROC-AUC **0.537**; a supervised forest gets **0.746**).

### Do the flags point at failed runs?

SECOM records which runs failed the line test, but the agent never uses those labels.
`eval/flags_vs_failures.py` compares the flags with them, across the contamination values the dashboard slider offers.
Lift is precision divided by the 6.6 % base failure rate.

| Contamination | Runs flagged | Failed among flagged | Precision | Recall | Lift |
|---|---|---|---|---|---|
| 0.01 | 16 | 4 | 0.250 | 0.038 | 3.77 |
| **0.05 (default)** | **79** | **13** | **0.165** | **0.125** | **2.48** |
| 0.10 | 157 | 17 | 0.108 | 0.163 | 1.63 |
| 0.20 | 314 | 25 | 0.080 | 0.240 | 1.20 |

The most extreme runs are somewhat enriched for failures, but the anomaly score as a whole barely ranks them (ROC-AUC 0.537).
A random forest trained on the labels (5-fold cross-validation) reaches 0.746, so the sensors do carry failure signal; unsupervised "unusual" is just not the same as "failed".

### What the report rests on

Reading the skills end to end shows three gaps between the report's tone and its evidence:

1. **The similar case is decided by the template, not the data.** Skill 2 embeds the sentence "multiple sensor anomalies detected, N samples" and compares it with three case descriptions. That sentence always matches the case "multiple sensors abnormal at once", whatever the data says.
2. **The past cases are illustrative.** The three cases, including yield drops such as "89 % to 61 %", are written in `skills/skill2_rag_search.py` as examples. The sample report then cites a "28 %p yield drop" as precedent. They should be labelled as examples or replaced by real incident records.
3. **The LLM never sees sensor values.** It receives the count and the first five indices of flagged runs. SECOM's 590 sensors are anonymised, so causes such as "RF power instability" or "chamber pressure drift" in the report cannot come from the data; they come from the model's general knowledge.

The paper input is also thin: only the first 3,000 characters (abstract and introduction) are passed on, not passages retrieved for the case at hand.

### Limitations

- One dataset, one random seed for the forest.
- The LLM output is not scored; the points above are from reading the code and the sample report.

## 🔭 What came next

1. Calibrate the detector against the labels: choose the threshold for a target recall of failed runs, or use the labelled model as the first skill.
2. Pass the LLM the sensors that drive each flag (feature contributions), so the report is about this data and says when the cause cannot be known from anonymised sensors.
3. Replace the three example cases with a real incident log, and retrieve paper passages by relevance instead of taking the first 3,000 characters.
4. Score the reports: does the named cause match the sensors that moved, and does the risk level track the failure rate of the flagged runs.

## 🗂️ Repository layout

| Path | Contents |
|---|---|
| `agent.py`, `main.py` | Agent flow over the four skills |
| `skills/skill1_anomaly_detect.py` | SECOM loading and Isolation Forest |
| `skills/skill2_rag_search.py` | Document Parse, embeddings, case matching (with the three example cases) |
| `skills/skill3_llm_analyze.py` | Solar Pro analysis prompt |
| `skills/skill4_report.py` | Report writer |
| `dashboard.py` | Streamlit dashboard |
| `data/paper1_anomaly.pdf` | Hwang, Park, Bin and Hwang, "Anomaly Detection in Time Series Data and Its Application to Semiconductor Manufacturing", IEEE Access 11 (2023), doi:10.1109/ACCESS.2023.3333247, CC BY 4.0 |
| `report_20260403_210156.txt` | Sample agent output |
| `eval/flags_vs_failures.py` | Evaluation against SECOM labels, with its result file |
| `docs/JOURNEY.md` | How the agent developed |

## 🧠 What I learned

An agent that chains detection, retrieval and generation can produce a fluent report from very weak evidence, and every step looks reasonable on its own.
The check that mattered was the cheapest one: comparing the first skill's output with the labels the dataset already had.

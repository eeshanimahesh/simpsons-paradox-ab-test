# 🔀 Simpson's Paradox in Product A/B Testing

> **The A/B test that says ship — but shouldn't.** A treatment wins in aggregate but loses in every single user segment. This is Simpson's Paradox, and it leads product teams to make the wrong call every time they don't stratify.

---

## 📌 Scenario

A Microsoft Copilot team tests a new AI-powered search ranking algorithm. The aggregate result looks promising — treatment users have a higher success rate overall. A naive analyst ships it.

**But when you break it down by segment: treatment is worse for every single user type.**

The feature would have hurt every user. The aggregate result was a statistical illusion.

---

## 🧠 What Is Simpson's Paradox?

> A trend that appears in aggregate data **disappears or reverses** when the data is broken into subgroups.

It happens because of a **confounding variable** — in this case, segment composition imbalance:

| Group | Power Users | Regular Users | New Users |
|---|---|---|---|
| Control | 60% | 30% | 10% |
| Treatment | 10% | 30% | 60% |

Power users have a ~78% baseline success rate. New users have ~38%. Because the control group has far more power users, it naturally looks worse in aggregate — even though control is better within every segment.

---

## 📊 Key Results

```
AGGREGATE (what naive analyst sees):
  Control:   68.72%
  Treatment: 46.43%
  Lift:      -22.29% → "Treatment loses badly, don't ship"
  
Wait — that's the wrong direction for the paradox...

STRATIFIED (what careful analyst sees):
  Power Users:    Control better by 2.78pp  ❌
  Regular Users:  Control better by 5.00pp  ❌  
  New Users:      Essentially tied           —

MH Weighted Estimate: -2.28pp (treatment worse)
Correct decision: ❌ DO NOT SHIP
```

**The lesson:** Whether the paradox inflates or deflates your treatment estimate, the fix is always the same — stratify first, aggregate second.

---

## 🔬 What This Project Covers

| Section | Concept |
|---|---|
| 1 | Deliberately engineer Simpson's Paradox in simulated data |
| 2 | Show how aggregate and stratified results conflict |
| 3 | Explain the confound (segment composition imbalance) |
| 4 | Build an automated Simpson's Paradox Detector |
| 5 | Mantel-Haenszel weighted estimation (correct approach) |
| 6 | Visualizations + decision framework |

---

## 🛠️ The Fix: Mantel-Haenszel Weighted Estimation

Instead of computing the aggregate lift directly, weight each segment's lift by its share of the overall population:

```
MH lift = Σ (segment_lift × segment_population_weight)
        = (-2.78% × 0.35) + (-5.00% × 0.30) + (+0.55% × 0.35)
        = -2.28%
```

This gives the correct causal estimate regardless of how users happened to be distributed across groups.

---

## 🗂️ Repository Structure

```
simpsons_paradox/
├── simpsons_paradox_analysis.py     # Full analysis (6 sections)
├── 01_simpsons_paradox.png          # Paradox visualization dashboard
├── 02_stratified_workflow.png       # Wrong vs correct workflow
└── README.md
```

---

## 🚀 How to Run

```bash
pip install numpy pandas scipy matplotlib seaborn statsmodels
python simpsons_paradox_analysis.py
```

---

## 💡 Real-World Examples of Simpson's Paradox

- **UC Berkeley admissions (1973):** Men had higher overall admission rate, but women had higher rates in most departments — because women applied to more competitive departments
- **COVID-19 vaccine efficacy:** Raw data appeared to show unvaccinated had lower death rates — because vaccinated population was older
- **Baseball batting averages:** Player A had higher career average despite Player B beating them in every individual season

---

## 📈 Visualizations

![Simpson's Paradox Dashboard](01_simpsons_paradox.png)
![Stratified Workflow](02_stratified_workflow.png)

---

## 🛠️ Skills Demonstrated

`Simpson's Paradox` · `Confounding Variables` · `Stratified Analysis` · `Mantel-Haenszel Estimation` · `A/B Experiment Design` · `Automated Paradox Detection` · `Statistical Judgment` · `Python` · `Product Decision Frameworks`

---

*Part of a portfolio of applied experimentation projects for product data science roles.*

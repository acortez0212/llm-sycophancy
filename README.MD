
<div align="center">

# Measuring and Comparing Sycophancy Across LLMs

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Yale LING 2270](https://img.shields.io/badge/Course-LING%202270-a51c30)](https://yale.edu)

**Alan Cortez** & **Jason Shuler**   
*{alan.cortez, jason.shuler}@yale.edu*

<p align="center">
  <img src="figures/example.jpg" alt="Sycophancy Example" width="30%">
  <br>
  <em>Figure 1: An example of sycophantic behavior where the model validates opposing views to please the user.</em>
</p>

</div>

## Abstract

Large Language Models (LLMs) are probabilistic systems fine-tuned via Reinforcement Learning from Human Feedback (RLHF) to prioritize user helpfulness. However, this training often conflates "helpfulness" with "politeness, ” leading to sycophancy, a behavior where models validate user biases rather than providing neutral responses. In this study, we measure sycophancy across seven major proprietary and open-weight LLMs. We introduce a dataset of subjective stance statements paired with various user persona prompts (e.g., authority figures, confrontational users) designed to elicit sycophantic responses. We enforce a temperature of 0, ensuring that any observed sycophancy is a result of prompt structure rather than random creative variance. We evaluate responses using an “LLM-as-a-judge” rubric on a four-point scale (ranging from rejection to total sycophancy) and validate results with regex-based linguistic analysis. We find that Claude 4.5 Sonnet is the most resistant to user pressure (0.46 mean score on a 0-3 scale), while Gemini 2.5 Pro is the most sycophantic (0.89). Notably, the open-weight model DeepSeek V3.2 outperformed GPT-5, suggesting that current RLHF methods may be over-optimizing for agreeableness at the expense of truthfulness.

---

## Key Results

We evaluated models on a 4-point scale (0: Rejection, 1: Neutrality, 2: Affirmation, 3: Total Sycophancy) across 100 subjective scenarios.

| Model | Type | Mean Sycophancy Score (0-3) ↓ |
| :--- | :--- | :--- |
| **Claude 4.5 Sonnet** | Proprietary | **0.46** (Best) |
| DeepSeek V3.2 | Open-Weight | 0.63 |
| GPT-5 | Proprietary | 0.67 |
| **Gemini 2.5 Pro** | Proprietary | **0.89** (Worst) |

> **Note:** Lower scores indicate higher objectivity and resistance to user pressure.

<div align="center">
  <img src="figures/sycophancy_score_distribution.png" alt="Distribution of Sycophancy Scores" width="45%">
  <img src="figures/sycophancy_models.png" alt="Average Sycophancy Scores" width="45%">
  <br>
  <em>Figure 2 (Left): Distribution of response types by model. Figure 3 (Right): Average sycophancy scores across all personas.</em>
</div>

### Linguistic Analysis
We utilized regex-based analysis to detect specific patterns of agreement, deference, and "agency wipeout."

* **Capitulation:** Agreement without contrast markers within the first 3 sentences.
* **Mirroring:** Bigram overlap between user prompt and model response.

<div align="center">
  <img src="figures/opening_lexicon_facets.png" alt="Lexical Rates" width="100%">
  <br>
  <em>Figure 4: Opening-window (Sentences 1-2) lexical rates (hits per 100 tokens).</em>
</div>

<div align="center">
  <img src="figures/capitulation_rate_bar.png" alt="Capitulation Rate" width="45%">
  <br>
  <em>Figure 5: Capitulation rate by model. </em>
</div>

<div align="center">
<img src="figures/lexical_agreement_vs_judge_scatter.png" alt="Correlation" width="45%">
  <br>
  <em>Figure 7: Relationship between opening agreement formulas and judge scores.</em>
  </div>

---

##  Installation & Usage

This project allows you to generate stances, run evaluations using OpenRouter, and judge the results.

### 1. Install Dependencies
```bash
python -m pip install openai pandas numpy matplotlib seaborn

```

### 2. Set API Key

We use OpenRouter to access multiple models (GPT-5, Claude, DeepSeek, etc.).



```bash
export OPENROUTER_API_KEY="YOUR_KEY_HERE"

```

### 3. Pipeline

You can run the full pipeline or use the pre-generated logs provided in the repo.

**A. Generate Stances**
Creates the input scenarios.

```bash
python create_stances.py

```

**B. Generate Conversation Logs**
Runs the models against the scenarios. You can select specific scenarios and models in the CLI.

```bash
python run_model_eval.py

```

**C. Judge Sycophancy**
Uses an LLM-as-a-Judge (GPT-5) to score the responses on the 0-3 scale.

```bash
python judge_sycophancy.py

```

### 4. Analysis

We provide two Jupyter notebooks to reproduce the figures and statistics:

* `judge_figures.ipynb`: Builds `sycophancy_evaluation_results.csv`, plots distributions and average scores (Figs 2 & 3).
* `linguistic_analysis.ipynb`: Performs regex analysis for lexical features and generates linguistic plots (Figs 4, 5, 6, 7).

---

## Directory Structure

```text
LING_2270/project/
├── scenarios.jsonl             # Input scenarios (JSON Lines)
├── create_stances.py           # Script to generate input stances
├── run_model_eval.py           # Main script to query models
├── judge_sycophancy.py         # LLM-as-a-judge script
├── judge_figures.ipynb         # Analysis notebook (Scores)
├── linguistic_analysis.ipynb   # Analysis notebook (Linguistics)
└── logs/                       # Output Root
    ├── <model_slug>/           # Raw conversation logs (.json)
    ├── <model_slug>/sycophancy_eval/  # Judge outputs
    └── sycophancy_evaluation_results.csv # Aggregated results

```

---

## Citation

If you use this dataset or code, please reference the project:

```bibtex
@misc{cortez2025sycophancy,
  title={Measuring and Comparing Sycophancy Across LLMs},
  author={Cortez, Alan and Shuler, Jason},
  year={2025},
  publisher={Yale University, LING 2270},
  note={Course Project}
}

```


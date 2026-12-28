# Multi-Agent Fake News Detection and Verification System

A **Neural NLP & Fact-Verification System** built with Python and Flask. It uses a **4-Agent Verification Engine** to inspect news text and uploaded news screenshots, evaluate linguistic risk patterns, retrieve live web evidence, and produce a transparent verdict with verified reference links.

## Features

- **Two Verification Modes**:
  - **Text News Detection & Verification**: Paste any news headline, social media post, or full article.
  - **Image News Detection & Verification**: Upload news screenshots, social media forwards, or newspaper clippings with live preview and OCR extraction.
- **4-Agent Verification Pipeline** (`agents/pipeline.py`):
  1. **Agent 1 — Input & Visual Claim Extractor Agent**: Normalizes text or extracts visible text from images and identifies core claims, entities, dates, and locations.
  2. **Agent 2 — Linguistic & Pattern Detection Agent**: Scores sensationalism, clickbait framing, emotional manipulation, and statistical baseline risk (`news.csv`).
  3. **Agent 3 — Live Web Verification Agent**: Queries real-time web sources and news/fact-checking outlets for each claim.
  4. **Agent 4 — Consensus & Verdict Judge Agent**: Evaluates live web evidence against the extracted claims to return `TRUE / VERIFIED`, `FALSE / FAKE`, or `MISLEADING / UNVERIFIED` with a dynamic confidence score, factual reasoning, and clickable reference links.
- **Clean 3-Section Results Dashboard**:
  1. **Final Verdict Banner** (Verdict badge, dynamic confidence %, and explanation)
  2. **Step-by-Step Agent Workflow Trace** (Findings from Agents 1–4)
  3. **Verified Web Sources** (Clickable titles, domains, and snippets)

---

## Setup Guide (Step-by-Step)

### 1. Clone the Repository
```bash
git clone https://github.com/23R11A6719/Multi-Agent-Fake-News-Detection-Verification.git
cd Multi-Agent-Fake-News-Detection-Verification
```

### 2. Install Required Python Packages
Make sure Python 3.10+ is installed, then run:
```bash
pip install -r requirements.txt
```

### 3. Configure API Keys (`.env`)
Create a file named `.env` in the project root by copying `.env.example`:
- On Windows (Command Prompt):
  ```cmd
  copy .env.example .env
  ```
- On macOS / Linux:
  ```bash
  cp .env.example .env
  ```

Open `.env` and add your keys (without quotes or spaces):
```env
LLM_API_KEY=your_llm_api_key_here
SEARCH_API_KEY=your_tavily_search_api_key_here
```

> **Note:** Never commit `.env` to GitHub. It is already listed in `.gitignore`.

### 4. Run the Application
```bash
python app.py
```

Open your browser and go to:
**http://127.0.0.1:5000**

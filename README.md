# 🛒 Olist AI Data Analyst: Agentic Text-to-SQL & Automated Reporting

Ask business questions in plain English ("Which categories made the most money in 2018?") and an
LLM agent **plans the steps, writes SQL, runs it, checks the results and answers**, showing every
query it ran. It also generates a **weekly sales and customer-retention report** automatically.

Built on the real [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
(~100k orders, 2016–2018, 8 linked tables).

**Live demo:**  [Launch Olist AI Data Analyst](https://olist-sql-agent-anurag.streamlit.app/)   

**Built with:** Python · LangGraph · LangChain · Groq API · SQLite · Streamlit

---

## Features

- **Agentic workflow (LangGraph):** the LLM decides which tools to call, in what order, and retries
  when a query fails
- **3 tools:** `run_sql` (database), `search_reviews` (full-text search of customer comments),
  `calculator` (growth rates, ratios)
- **Schema-aware prompt with few-shot examples** so the model writes correct joins and uses the
  right business definitions (e.g. unique customers vs. per-order customer IDs)
- **Guardrails:** read-only database, SQL validation, query timeout, row limits, step limit and an
  output check that flags numbers not backed by a query
- **Transparent answers:** every SQL query and its result table are shown in the chat
- **Weekly report:** KPIs (orders, revenue, new vs. returning customers, repeat rate, reviews,
  late deliveries), week-over-week changes and an LLM-written executive summary
- **Evaluation:** 40 questions with reference SQL to measure text-to-SQL accuracy
- **32 automated tests** that run offline on every push (GitHub Actions)

## How it works

```mermaid
flowchart LR
    U[User question] --> A
    subgraph LangGraph agent
        A[agent<br/>LLM plans and picks tools] -->|tool calls| T[tools<br/>run_sql · search_reviews · calculator]
        T -->|results| A
        A -->|final answer| C[check<br/>output guardrail]
    end
    T <--> DB[(SQLite<br/>Olist data)]
    C --> R[Answer + SQL + result tables]
```

1. The **system prompt** contains the database schema, notes on tricky columns, business
   definitions (how to compute revenue, late deliveries, etc.) and 5 example question → SQL pairs.
2. The **agent node** sends the conversation to the LLM, which either answers or requests tool calls.
3. The **tools node** runs the requested tools. SQL errors are returned to the LLM as text so it
   can fix its query and try again.
4. Steps 2–3 repeat (up to 8 tool calls) until the LLM has enough data to answer.
5. The **check node** makes sure the answer isn't quoting numbers that no tool produced.

### Example (illustrative; numbers are from the real data)

> **Q:** By what percentage did orders grow from October to November 2017?
>
> 🗄️ `run_sql`: counts orders for 2017-10 and 2017-11 → 4,631 and 7,544
> 🧮 `calculator`: `(7544 - 4631) / 4631 * 100` → 62.9
>
> **A:** Orders grew by about 62.9%, from 4,631 in October to 7,544 in November 2017.

## Guardrails

| Layer | What it does | Where |
|---|---|---|
| SQL validation | Only one `SELECT`/`WITH` statement; blocks `INSERT`, `UPDATE`, `DELETE`, `DROP`, `PRAGMA`, `ATTACH`… | `agent/guardrails.py` |
| Read-only database | Opened with `mode=ro` and `PRAGMA query_only`, so writes are impossible even if validation missed something | `agent/database.py` |
| Timeout & row cap | Queries stop after 10 s; max 1,000 rows fetched, 30 rows shown to the LLM | `agent/guardrails.py` |
| Step limit | Max 8 tool calls per question, then the agent must answer | `agent/graph.py` |
| Output check | Adds a warning if the answer has figures but no tool returned data | `agent/graph.py` |
| Error recovery | Failed queries are sent back to the LLM with the error message | `agent/tools.py` |

## Project structure

```
olist-sql-agent/
├── app.py                 # Streamlit app: chat + weekly report tabs
├── agent/
│   ├── config.py          # paths, models, guardrail limits
│   ├── database.py        # downloads the CSVs, builds the SQLite database
│   ├── prompts.py         # schema-aware system prompt + few-shot examples
│   ├── tools.py           # run_sql, search_reviews, calculator
│   ├── guardrails.py      # SQL validation, timeout, row cap, output check
│   ├── graph.py           # LangGraph agent (agent -> tools -> check)
│   └── reports.py         # weekly sales & retention report
├── evaluate.py            # text-to-SQL accuracy on 40 questions
├── eval/questions.json    # 40 questions with reference SQL (easy / medium / hard)
├── reports/               # generated weekly reports (one sample included)
├── tests/                 # 32 offline tests (fake LLM + tiny test database)
└── .github/workflows/     # runs the tests on every push
```

## The data

8 tables are loaded into SQLite (`customers`, `orders`, `order_items`, `payments`, `reviews`,
`products`, `sellers`; category names are translated to English). The geolocation table is skipped
because no questions need it. A full-text index is built over the review comments (in Portuguese).

The CSVs are downloaded automatically the first time you run the app (~60 MB, about a minute) from
a [public GitHub copy](https://github.com/mara/mara-olist-ecommerce-data) of the Kaggle dataset,
pinned to a fixed commit. The data is licensed **CC BY-NC-SA 4.0** by Olist; it is not stored in
this repository.

## Run it locally

You need Python 3.11+ and a free Groq API key from <https://console.groq.com/keys>.

```bash
git clone https://github.com/<your-username>/olist-sql-agent.git
cd olist-sql-agent

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env               # then paste your Groq key into .env
python -m agent.database           # optional: build the database now (else the app does it)
streamlit run app.py
```

## Weekly report

From the app's **📊 Weekly report** tab, or from the command line:

```bash
python -m agent.reports                     # latest full week, LLM summary if GROQ_API_KEY is set
python -m agent.reports --week 2018-07-02   # any date inside the week you want
python -m agent.reports --no-llm            # rule-based summary, no API call
```

Reports are saved to `reports/weekly_report_<monday>.md`. All figures come from fixed SQL queries
(so they are always correct); the LLM only writes the summary. See
[`reports/weekly_report_2018-08-13.md`](reports/weekly_report_2018-08-13.md) for an example.

> The dataset tails off after mid-August 2018, so the latest full week is 13–19 Aug 2018.

## Evaluation

`eval/questions.json` has 40 questions (13 easy, 17 medium, 10 hard), each with a reference SQL
query. `evaluate.py` runs the agent on every question and marks it correct if:

- **SQL match:** the agent's final query returns the same values as the reference query (column
  order and names can differ; fractions vs. percentages are accepted), or
- **Answer match:** the final answer mentions the reference values (for questions the agent
  finishes with the calculator).

```bash
python evaluate.py             # resumes automatically if interrupted
python evaluate.py --limit 10  # run 10 questions at a time
python evaluate.py --summary   # rebuild the summary from saved results
```

Results go to `eval/summary.md`: overall accuracy, accuracy by difficulty, and every failed
question with the agent's SQL next to the reference SQL. Use the failures to improve the
few-shot examples and business rules in `agent/prompts.py`, then run the evaluation again.

> **Groq free tier:** each question takes 2–4 LLM calls and the free tier has daily request limits.
> If you hit the limit, the script stops and saves its progress; run it again later (or tomorrow)
> and it continues where it left off.

<!-- After running the evaluation, paste the accuracy table from eval/summary.md here -->

## Deploy on Streamlit Community Cloud (free)

1. Push this project to a **public** GitHub repo.
2. Go to <https://share.streamlit.io>, sign in with GitHub and click **Create app**.
3. Choose the repo, branch `main` and main file `app.py`.
4. Under **Advanced settings**, choose Python **3.12** and add the secret
   `GROQ_API_KEY = "your_key_here"`.
5. Click **Deploy**. The first visit downloads the data and builds the database (~1 minute).

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The tests build a tiny 4-order database and use a scripted fake LLM, so they need no internet or
API key. They cover the database build, every guardrail, all three tools, the agent loop (tool
use, error recovery, step limit, output check), the weekly report, the evaluation scoring and the
Streamlit app.

## Limitations and ideas

- Answers depend on the LLM; complex multi-step questions can still produce wrong SQL, which is why
  every query is shown to the user.
- Review comments are in Portuguese; the agent translates keywords, so searches can miss synonyms.
- Next steps: charts in answers, a semantic layer of saved metric definitions, and scheduled reports
  sent by email.

## License

Code: MIT. Data: CC BY-NC-SA 4.0 (Olist), downloaded at run time and not included in this repo.

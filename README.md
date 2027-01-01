# Safe Switching to Cheaper AI Models

A gateway that moves AI requests to a cheaper model only once live checks prove its answers are good enough, and moves them back by itself if they get worse. Built with Python, FastAPI, LiteLLM and Postgres.

## The problem

Most apps send every request to one expensive AI model. Many of those requests would be fine on a model that costs a tenth as much, but not all of them, and it's hard to tell which. The usual way is to try a cheap model on a hundred examples, see that the average looks fine, and switch. In the replay below, that picked a model that was clearly worse 24% of the time.

Picking a model for each request is already solved by free tools. This project handles the part they leave open: how much evidence is enough, and what happens when a model that was fine in March isn't fine in June.

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/architecture-dark.png">
  <img src="docs/architecture-light.png" alt="An app sends requests to a FastAPI gateway, and the expensive model answers. A sample goes to Postgres, where a worker tries the cheap models unseen, marks the answers and adds to the evidence. Once a cheap model is proven, the gateway sends it the requests. Prometheus and Grafana show what is happening.">
</picture>

1. The app sends each request to the gateway, and the expensive model answers.
2. A random share of requests is saved in Postgres for checking.
3. A worker takes those checks and tries the cheap models on them, out of sight.
4. The marks are added to the evidence in Postgres, together with any decision they lead to.
5. Once a cheap model is proven, the gateway sends it the requests. Checks carry on, and a drop in quality switches it back.

## How it works

Say a bank's app asks "is this message about a stolen card?" thousands of times a day.

1. **The expensive model keeps answering customers.** A share of requests is also sent to the cheaper models in the background, where nobody sees or waits for the answers.
2. **Every answer is marked.** Either the app reports the right answer once it knows it, or another AI model marks it.
3. **The evidence adds up.** The team sets how much worse is too much, 5 points in 100 by default. A cheap model takes over only when the evidence rules out a bigger gap than that.
4. **Checks carry on.** If the cheap model gets worse, the expensive one takes over again and the cheap one has to prove itself from scratch.

Apps call it like the OpenAI API, and name the kind of request:

```python
client = OpenAI(base_url="http://localhost:8080/v1", api_key="...")
client.chat.completions.create(
    model="any",
    messages=[{"role": "user", "content": "..."}],
    metadata={"kind": "stolen card alerts"},
)
```

## Results

### Replay of real answers

[LLMRouterBench](https://huggingface.co/datasets/NPULH/LLMRouterBench) published marked answers from leading models. Each rule below was replayed 400 times on 11 kinds of request, from coding to everyday questions. GPT-5 was the expensive model, with 9 to 11 cheaper ones to choose from. A kind is switched if it moved in the replay, so 4.8 means 4.8 of the 11 on average.

"Wrong" means the chosen model was really more than 5 points worse. "Saved" is the average cut in the bill after paying for every check, including $0.011 to have each pair of answers marked.

| How it decides | Kinds switched, of 11 | Switches that were wrong | Saved, 10,000 requests | Saved, 1 million requests |
| --- | --- | --- | --- | --- |
| Average of 100 checks | 7.4 | 24% | 42% | 53% |
| Average of 500 checks | 7.0 | 10% | -1% | 50% |
| Average of 2,000 checks | 6.9 | 5.1% | -107% | 49% |
| **The proof, this project** | 4.8 | **under 0.1%** | 6% | 31% |

- **Being sure costs money.** The proof saves less than switching on an average, because it turns down models it can't be certain about. Part of what the averages save comes from switches that made answers worse.
- **It stops early.** Four kinds had no cheaper model that was good enough. It gave up on those after 40 to 154 checks.
- **Small volumes don't pay.** At 10,000 requests a kind, there's little left after the checks. Spending on checks is capped for that reason.

### When an approved model gets worse

A worse model was swapped in behind the approved one's name. 400 runs each, with no false alarms in 400 steady runs of 4,000 checks.

| Kind of request | Against the expensive model, before and after | Caught | Checks needed, typical |
| --- | --- | --- | --- |
| Short facts | +6 to -23 points | 100% | 205 |
| Everyday requests | +3 to -14 | 100% | 509 |
| General knowledge | -3 to -9 | 100% | 1,245 |
| Bug fixes in real code | +10 to -8 | 70% within 6,000 | 2,928 |

Big drops are caught quickly. A model that ends up just past the limit takes thousands of checks, because so small a gap is hard to tell from luck.

### Live, on three small models

Three open models on one computer, with Qwen3 4B as the "expensive" one. Every check was marked against the known right answer.

| What was tried | What the checks showed | What it did |
| --- | --- | --- |
| Stolen card alerts, on real bank messages | Cheap model 94% right, expensive 86%, smallest 50% | Dropped the smallest, switched to the cheap one after 105 checks |
| The smallest model put in under the cheap one's name | 54% right, expensive 83% | Switched back after 177 checks |
| Refund sums | Expensive model 80% right, cheap 5%, smallest 0% | Gave up after 40 checks and kept the expensive model |

![The end of the live run: a worse model was put in under the cheap one's name, the drop alarm reached its limit, and the expensive model took over again.](docs/switch.jpg)

The models are free, so the prices in this run are made up. Every mark is in [`results/live.csv`](results/live.csv). It shows the switching working, not a saving. The commands are in [`live/`](live/README.md).

### Broken on purpose

These run as tests, with real processes, real Postgres and a stand-in for the AI providers.

| What was broken | What happened |
| --- | --- |
| Worse model swapped in behind the same name | Switched back |
| Customers start asking harder questions | Switched back |
| Workers killed mid-check, again and again through a switch | Every check counted exactly once |
| Cheap model's provider goes down | The expensive model answers, customers see no errors |
| Expensive provider goes down during a trial | The request fails. An unproven model never fills in |
| Cheap model fails or is very slow in a trial | Marked wrong, and customers don't wait |
| Postgres goes down | Everything goes to the expensive model |
| The AI marker favours a cheap model | The audit measures it, and that model is held to a tighter limit |

## Decisions

**A test you can look at all the time.** A normal significance test is only valid if you look once, and a dashboard is looked at constantly. This uses a sequential test by betting: the evidence is a stake that grows when the cheap model does well. If a model is really too much worse, the chance the stake ever reaches the bar stays at or under a set risk, however often it's checked. The team sets that risk once for each kind, 5% by default. It's shared between all the models on trial and all future trials, so the first trial gets half of it. *The cost: it needs more checks than a one-off test.* See [`proof.py`](switching/proof.py).

**One row decides.** The evidence, the model in charge and the decision sit in one Postgres row, and change in one transaction. A crash leaves the check waiting, never half counted. *The cost: checks for one kind are added one at a time.*

**An AI marker has to be tested first.** Markers make mistakes, and a marker that misses errors makes a worse model look fine. So it's tried on questions with known answers, and the limit is tightened by the worst flattery the audit can't rule out. With no audit, there's no switch. *The cost: in a replay with 1 mark in 10 flipped, wrong switches went from 2.2% to none, but it switched half as often.*

**The app says what kind of request it is.** Guessing the kind with another model would send some requests to a model that was never proven for them. *The cost: each app has to add one field.*

## Limits

- The replay uses test questions, not a company's real traffic, with prices from late 2025. Some kinds have as few as 60 questions, drawn many times over.
- The proof is about the average for a kind of request. One answer can still be worse.
- The promise holds for requests like the ones that were checked. If they change, the alarm has to catch it.
- If right answers only arrive for some requests, the proof only covers those.
- Streaming isn't supported.

## Run it

```sh
pip install -e ".[dev]"
python -m replay.run                 # the replay, about 30 seconds, no AI calls
docker run -d -p 5433:5432 -e POSTGRES_PASSWORD=pg postgres:18
pytest -n 4                          # the faults, about a minute
```

To run it live on free models, see [`live/`](live/README.md).

## Data

Marks and costs in `data/marks.parquet` come from LLMRouterBench (MIT). The questions themselves aren't included. Bank messages in `live/messages.json` are from [BANKING77](https://huggingface.co/datasets/PolyAI/banking77) by PolyAI (CC BY 4.0), cut down to six topics and relabelled.

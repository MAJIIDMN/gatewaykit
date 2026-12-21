# Toy traffic

`toy.jsonl` holds 400 synthetic chat requests written by `scripts/make_traffic.py --seed 7`
(`make traffic`). Nothing in it comes from real users. MIT, like the rest of the repo.

Each line:

| Field | Meaning |
|---|---|
| `id` | request id |
| `t` | seconds since the start; drives the replay clock |
| `api_key` | one of the three demo keys in `configs/toy.yaml` (45% team-a, 45% team-b, 10% team-c) |
| `group` | paraphrases of one question share a group |
| `difficulty` | `easy` (capitals, sums) or `hard` (long compare-and-explain prompts) |
| `expected` | the label the fake oracle provider returns when it "solves" the prompt |
| `variant` | which paraphrase template was used |
| `messages` | OpenAI chat messages |

Groups follow a Zipf-like popularity, so popular questions repeat and the cache has work to do.
Easy questions differ by one word across groups ("capital of France" vs "capital of Spain"),
which is what makes semantic false hits measurable.

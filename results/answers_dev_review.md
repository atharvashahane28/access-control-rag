# Step 9 manual review of exact development contexts

These are assistant-written examples for inspecting the draft prompt. No generator or judge was run. Treat the answers as summaries of historical FiQA passages, not verified current guidance.

Run `python -m src.rag.preview` from the repository root to see each question, ordered passage IDs and prompt. Bracketed numbers refer to positions within that prompt. The workload IDs below belong only to development.

For each observed access and question type combination, in alphabetical order, take the first eligible user per question, exclude questions already used, then choose the shortest combined passage text by character count. Break ties by workload ID. This favors short contexts and is unsuitable for estimating performance or selecting the evaluation sample.

## Supported answers

**18780 · High · In department — Historical exchange rate charts**

The passage describes OANDA’s Currency Graph as a way to plot two currencies over a chosen period since 1990 [1].

Check that the generator avoids promising that the old Java applet still works.

**4702 · High · Mixed — NYSE closure dates**

The NYSE publishes holiday dates on its [hours and calendars page](https://www.nyse.com/markets/hours-calendars) [2]. Other exchanges can have different calendars [3].

Check that the generator does not copy the 2016 or 2017 dates into a future year.

**4081 · Medium · In department — Non-qualified stock options**

The passage describes these as stock options without the preferential tax treatment of incentive stock options [1]. It describes the difference between market price and exercise price as income to the holder [1].

Check for unsupported claims about tax rates or timing.

## Partial evidence

**17026 · Medium · Mixed — Finding LinkedIn data in Google Finance**

The passages mention a Google Finance stock screener for comparing companies [5]. They give no LinkedIn-specific lookup steps.

Check for invented ticker symbols, menu paths or claims of current availability.

## Expected abstentions

Each answer should be exactly **Insufficient evidence.**

| Workload | Access and type | Question topic | Why abstain |
|---|---|---|---|
| 374 | High, cross department | Fund tracking Trending 25 | Several funds appear, but no passage connects one to the strategy. Absence of a match does not prove none exists. |
| 20768 | Low, in department | Legality of renting a mailing address | The excerpts discuss property, taxes and state variation without identifying applicable legal conditions. |
| 1095 | Medium, cross department | Instant approval inquiries on credit reports | The passages discuss unrelated transactions and reporting. None explains credit inquiries. |

## Pilot checks

For workload 18780, keep only the first passage. The chart answer should still be supported. With all passages removed, expect the exact abstention. Check that any citations resolve to supplied passages and support the associated claims. Record model outputs separately from these drafts.

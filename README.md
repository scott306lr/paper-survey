# paper-survey

> **Moved to [lr-skills](https://github.com/scott306lr/lr-skills/tree/main/plugins/paper-survey).**
> The code here is the last version before the move. If you installed the plugin from here,
> this gets you the current one: `claude plugin update paper-survey@paper-survey`

A Claude Code plugin that surveys a research field, for a researcher who wants to know what
to read, what works best today, and what is new. It searches
[Semantic Scholar](https://www.semanticscholar.org/) for your question, follows citations
in both directions, grades papers by how much they matter to you, and reads the core in
depth.

## What you get

- **The core papers**: a reading list, what the field builds on, and whether it held up.
- **The state of the art** as a table: what leads in each setting, its result and baseline,
  who measured it, and what speaks against it.
- **New directions**, also those that do not win yet, and open questions.
- **A map**: a web page with the table, the directions, and every paper of the survey by
  date and sub-topic. You get it as a private artifact on claude.ai and as a file.

![The state of the art tab of a map: a table with the columns setting, what leads, result against baseline, setup, who and when, and what speaks against it. Its first five rows compare diffusion and autoregressive language models on matched data, knowledge and mathematics, and agents.](docs/state-of-the-art.png)

*From a survey on how close diffusion language models are to autoregressive (AR) ones: the
first five of the twelve settings in its table. It was corrected after another Claude
checked it. No expert did.*

![The timeline of the same map, from 2021 to 2026, with a lane for each of five sub-topics. Lines join the selected paper, DiffusionGemma, to the papers it builds on and to those that build on it.](docs/timeline.png)

*The timeline of the same survey, cut to the 32 papers of the highest grade.*

It lands in one folder: `SUMMARY.md`, the map `atlas.html`, and in `notes/` a note for each
paper read in depth. For a question about tools or practice, `web-sources.md` has what
documentation and blogs say.

## Install

You need Claude Code, Python 3.10 or newer, and macOS or Linux.

```bash
claude plugin marketplace add scott306lr/lr-skills
claude plugin install paper-survey@lr-skills
```

### Set up your Semantic Scholar key

A survey sends more requests than Semantic Scholar answers without a key. Keys are free:
[request one](https://www.semanticscholar.org/product/api#api-key-form) and it comes by
email. Then paste this into your terminal, and paste the key when it asks:

```bash
{ mkdir -p ~/.config/s2 && chmod 700 ~/.config/s2
printf 'Paste your key, then press Enter: '; read -rs S2_KEY; echo
printf '%s\n' "$S2_KEY" > ~/.config/s2/api_key; unset S2_KEY; }
```

The key does not show as you paste it, and stays out of your shell history. Only your
account can read the file. If `S2_API_KEY` is set where you start Claude Code, that key is
used instead.

## Start a survey

Inside Claude Code, in the folder where it should live:

```
/paper-survey:paper-survey how can speculative decoding stay fast at large batch sizes?
```

It settles with you the question, the sub-topics, the scope, the years and what makes a
paper matter. Later it stops twice to show what it found and what it left out, and you can
change any of that. If you want no stops, say so when you start.

The survey in the pictures ran without stops, read 20 papers in depth and took about 70
minutes. Checking and correcting its summary came on top. It takes longer when Semantic
Scholar is busy. The papers are read by subagents, which count towards your Claude usage.

Weeks later, bring it up to date with the same command:

```
/paper-survey:paper-survey bring the survey in my-survey/ up to date
```

To update the plugin, run `claude plugin update paper-survey@lr-skills` and restart
Claude Code.

## How far to trust it

- **Claude gives the grades**, 1 to 5, by title, and by abstract where the title does not
  settle it. It keeps papers from 3 up. Read those that matter to you yourself.
- **Many papers at the end of its list stay unread**, even by title. The summary says how
  many.
- **It misses papers, more so on a broad question.** Held against two reviews by experts,
  the newest survey on a narrow question found 41 of their 42 papers and kept 33. On a
  broad one it found 34 of 48 and kept 21, so look at what it leaves out, too. That is one
  run each: [how it was measured](evals/README.md#whole-surveys).

## What it sends where

- **Semantic Scholar** gets your key, search words from your question, and the papers it is
  asked about. The key goes nowhere else and is never written into the survey.
- **Crossref and arXiv** are asked for missing reference lists, and get the name of this
  plugin.
- **GitHub and Hugging Face** are asked about code that papers link to. GitHub also gets
  your `GITHUB_TOKEN` or the token of your `gh` login, if there is one.
- **Claude** reads papers on arXiv and ar5iv, and other web pages when your question is
  about tools or practice.
- **Google** serves the fonts of the map each time you open it.
- **claude.ai** stores the map as an artifact, with Claude's notes and grades in it, where
  your Claude Code can make one. Only you can open it until you share it. To keep the map on
  your computer alone, say so when you start.

If you share a survey, credit Semantic Scholar, as
[its license](https://www.semanticscholar.org/product/api/license) requires. The map does
so by itself. It also holds the abstracts of its papers, which keep licenses of their own.

## License

[MIT](LICENSE)

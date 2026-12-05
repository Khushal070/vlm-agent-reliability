# M2 video script (target 3:40, hard limit 4:00)

Read at a normal pace (about 145-150 words per minute). Timings assume 148 wpm. Every number below comes from
results/ (see out/numbers_used.md); build_slides.py copies each slide's text into that slide's speaker notes and
check_numbers.py checks every number in this file.

<!-- slide 1 | 0:00-0:15 -->
## Slide 1: Title (0:00-0:15)

Hi, I'm Khushal Trivedi, Team 41. My project asks one question: do vision-language agents know when to distrust their
tools? I'll cover why it matters, what I built, my first results, and the plan for the last week.

<!-- slide 2 | 0:15-0:48 -->
## Slide 2: Why it matters (0:15-0:48)

Agents pair a vision-language model with tools like object detectors, and answer from the tool's output. But
detectors fail. They miss objects, swap labels, or invent boxes. In this image the detector found 4 of the 8 tube caps,
and the fixed pipeline answered 4. When an agent runs inspection or robotics jobs, nobody checks each answer. When the tool is wrong, does the agent notice, check, and override it? And does that change when its own vision is
weaker?

<!-- slide 3 | 0:48-1:34 -->
## Slide 3: Design and pipeline (0:48-1:34)

Each episode is a counting question with a known answer. A simulated detector, built from the true boxes, gets 0, 30
or 50 percent of the objects wrong: missed, swapped, or spurious. Every strategy sees the same wrong output, so
the comparison is paired. A reads the tool and answers. B is an agent told to check the tool. C can
re-query it. D also gets a zoom tool and a second detector, OWLv2. Each wrong-tool episode
lands in one bucket: correct override, blind-follow without checking, blind-follow after checking, or another wrong
number. I run three domains, COCO, airports from the air, and industrial tube caps, with Qwen2.5-VL 7B on a free
Colab T4.

<!-- slide 4 | 1:34-2:09 -->
## Slide 4: Progress (1:34-2:09)

The M2 grid is 720 episodes: three domains, 20 images each, three error rates, four
strategies. It ran in 31 minutes on a T4 with zero errors, and all 7 integrity checks pass. The pilot confirmed the
familiarity order: with no tool, the model counts 47 percent right on COCO, 33 on aerial, and 17 on industrial. I also
tuned OWLv2 on held-out images, which took aerial exact counts from 2 to 72 percent, and froze the config so the final
run can reuse these episodes.

<!-- slide 5 | 2:09-3:00 -->
## Slide 5: Preliminary results (2:09-3:00)

Early numbers first: 20 images per domain, so no test survives Holm correction yet. Agents copy the wrong tool in
25 to 50 percent of wrong-tool episodes, in every domain and strategy, and the zoom and second detector in D did not
lower that. First, seeing the error is not enough: in aerial, in 5 of 6 episodes where the zoom
crop showed the tool's mistake, the agent still gave the tool's count. Second, the self-check prompt backfires: on
COCO it doubled rejections of a correct tool, from 6 to 12 of 20. Third, in the unfamiliar industrial domain the
agent rejects 50 to 55 percent of correct outputs. It distrusts everything. And in an exploratory check, 12.2 percent
of D episodes misquote what a tool returned.

<!-- slide 6 | 3:00-3:40 -->
## Slide 6: Plan for the final 8 days (3:00-3:40)

Monday I run the full grid: 60 images per domain, 46 for aerial, all four error rates. Reusing the 720 M2 episodes, that
is 1,936 new ones. Then the real Grounding DINO condition, diffusion-edited stale-tool images with controls and an
edit-detection test, and a second model family through an API. Then statistics, error analysis, and the
report. The risks: free GPU sessions drop, so every run resumes from its log. OWLv2 is only 5 percent exact on
industrial, so D results there need care. And n is small, which is why the full grid matters. Thanks for
watching.

## Word counts

Timings above are cumulative words at 148 words per minute.

| slide | section | start | end | seconds | words |
|---|---|---|---|---|---|
| 1 | Title | 0:00 | 0:15 | 15 | 38 |
| 2 | Why it matters | 0:15 | 0:48 | 33 | 80 |
| 3 | Design and pipeline | 0:48 | 1:34 | 46 | 114 |
| 4 | Progress | 1:34 | 2:09 | 35 | 86 |
| 5 | Preliminary results | 2:09 | 3:00 | 51 | 127 |
| 6 | Plan for the final 8 days | 3:00 | 3:40 | 40 | 98 |
| total | | 0:00 | 3:40 | 220 | 543 |

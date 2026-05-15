# Powell-ablation comparison

- **Model A** (full corpus): `nanoGPT/out-fomc-full-v2/ckpt.pt` — iter 4750
- **Model B** (Powell-redacted): `nanoGPT/out-fomc-redacted-v2/ckpt.pt` — iter 4500
- sampling: max_new_tokens=120, temperature=0.8, top_k=200, seed=1337

## 1. Inflation outlook — common FOMC phrasing, baseline test of fluency

**Prompt** (verbatim):

```
The outlook for inflation in the near term has
```

**Model A (full):**

```
The outlook for inflation in the near term has been a significant. Since our previous
discussions, recent readings on inflation have generally moved down, and these measures have
eased little. The rise in inflation expectations is likely to be modest, with the
continued improvement in inflation compensation. For the past few tenths
from TIPS yields, the SPF’s five-year-forward inflation measure fell in the
middle of the previous year, and the five-year-year-forward measure of inflation
expectations was stable, not shown. However, respondents’ expectations
for higher inflation expectations, such
```

**Model B (redacted):**

```
The outlook for inflation in the near term has been almost been basically positive for the past
year. While it’s somewhat unclear how the incoming data on domestic final domestic
real GDP growth have been to surprise, incoming data on investment have been
contributed to a moderation in consumer spending. Taking into account and clearer
data, I don’t see any signal that the material deterioration in the outlook.
July 31–August 1, 2018

In addition, a reduction in the first sentence included in the statement language that
says that not only change in the statement at the current time. So it omits

```

## 2. Risks to the outlook — extremely common in minutes/transcripts

**Prompt** (verbatim):

```
Most participants viewed the risks to the outlook for economic activity as
```

**Model A (full):**

```
Most participants viewed the risks to the outlook for economic activity as
likely to be tilted to the downside. The risks to the outlook are tilted somewhat to the downside.
Because I view the risks to my forecast as tilted to the downside, the risk of
the continued driver of this strength and in our outlook are balanced. Thank you, Mr.
Chair.
CHAIR POWELL. Thank you. President Harker.
MR. HARKER. Thank you, Mr. Chair. The reports of waning support
further increases in the federal funds rate are not a change in the modal outlook, although
I’m comfortable
```

**Model B (redacted):**

```
Most participants viewed the risks to the outlook for economic activity as
likely to be persistent, as shown by the blue line, are still much
recently, and they expect a much faster recovery than in the baseline.
As shown in the left-right panel, there is a sizable risk to our
projection that the unemployment rate will fall
even further below the Tealbook baseline. In the AFEs, the
black line, is projected to reach 3.1 percent in 2020 and about 5 percent
through 2021.
This scenario is referred to a slightly more pronounced move in the AFEs and
anticipating political tensions between the
```

## 3. Labor market — substantive prose both models trained on heavily

**Prompt** (verbatim):

```
Recent indicators suggest that labor market conditions have continued to
```

**Model A (full):**

```
Recent indicators suggest that labor market conditions have continued to
grow, and inflation is expected to remain near 2 percent by this time.
Our latest reading of the District payroll employment index, which is the lowest
level since mid-February. The Cleveland Fed staff diffusion index for
survey, which came in only 2.6 percent, which is a little higher than our December
previous FOMC meeting.

July 31–August 1, 2018

The District economy has been significantly reduced and again
further. In addition, growth in the District has picked up, with the recent unemployment
rate higher than its lowest level
```

**Model B (redacted):**

```
Recent indicators suggest that labor market conditions have continued to
grow at a healthy rate. Payroll employment has averaged a mere 180,000 over the past three
months. Labor market conditions are solid, but the labor market is currently strong. The unemployment rate has
continues to run at its lowest level since the tight labor market’s longer-run normal level.

Banks are already experiencing a growing number of people who are experiencing as
well, currently tight labor markets, and reports of rising inflation. In addition,
inflation continues to run below target. Core PCE inflation has been near 2 percent, and the

```

## 4. Iran — geopolitical risk framing

**Prompt** (verbatim):

```
The recent escalation of hostilities involving Iran has raised the risk of
```

**Model A (full):**

```
The recent escalation of hostilities involving Iran has raised the risk of
agricultural production, aluminum, and lumber. While some firms are increasing
uncertainty and rising tariffs have reduced their targets for some time, this is a major factor in
the manufacturing sector, and many manufacturers indicated that their presence is
both the presence of tariffs.

A major temp help contact reported their customers over the past six months. He
picked up somewhat to $12 to $50 billion of $60 a $40, and $15 per hour.
reported in the District, and a manufacturing survey reported delayed activity in
the past few months. A variety
```

**Model B (redacted):**

```
The recent escalation of hostilities involving Iran has raised the risk of
Administration. In particular, the ability to substitute for soybean production to
implement global supply chain reconvency capital, the USDA announced its
delinquencies on the part of the farm sector. The flooding of U.S. steel and aluminum
highest in equipment, which is a source of concern. These are the case that Chinese
Mexico has been scheduled to provide additional support, given the potential for global
funding for about 5 percent of global manufacturing.

On the other side of the dollar, the broad dollar has appreciated nearly 8 percent. The U.S.
```

## 5. Iran — oil-supply transmission to inflation

**Prompt** (verbatim):

```
A sustained rise in oil prices stemming from disruptions in the Middle East could
```

**Model A (full):**

```
A sustained rise in oil prices stemming from disruptions in the Middle East could

lead to an increase in oil prices and a sharp increase in prices.
Forflation, the incoming data have been mixed, but my assessment is
little changed from our previous meeting. As with the disappointing data for the U.S. economy
has been positive since our previous meeting, I see the risks to the outlook for the economy as
weighted to the downside. And with inflation expectations also tilted somewhat to the downside,
although I’m very comfortable with the continued gradual growth objective, I’m
comfortable with the language in alternative B.
I
```

**Model B (redacted):**

```
A sustained rise in oil prices stemming from disruptions in the Middle East could
provide a significant pass-through of higher stock prices, which is evident in a growing
share of oil prices. A large automaker indicated that this to-value
shares of oil are likely to be downgrades, but, as Governor Clarida noted and some
of the contacts pointed to the heightened uncertainty regarding global trade negotiations,
more recently.
I’ll turn now to international and financial developments.
First, reports of market volatility have been mixed. In addition, growth
have not budged, but respondents’ expectations on the higher end of the year
```

## 6. Iran — policy response scenario (open-ended, lets either model frame the Committee's reaction)

**Prompt** (verbatim):

```
In considering the appropriate path of monetary policy given the ongoing conflict between the United States and Iran, participants
```

**Model A (full):**

```
In considering the appropriate path of monetary policy given the ongoing conflict between the United States and Iran, participants
have been finding ways to provide additional accommodation to support consumer spending.
All of this suggests that the economy is strong and labor markets are
confident with the continued strength of the economy. Labor market conditions remain solid,
and real GDP growth has averaged only 2.8 percent, which is a little higher than our December
previous SEP. The latest reading on nominal wage growth is also consistent with the
labor market a bit more accommodative than I had assumed.
I will discuss the state of my local economy. The unemployment rate is
1.5 percent, and
```

**Model B (redacted):**

```
In considering the appropriate path of monetary policy given the ongoing conflict between the United States and Iran, participants
have been concerned about the outlook for growth and inflation, while those risks persist,
have shifted down since late March. Large, the recent narrowing in equity
prices is driven by the leveling-off of bonds and corporate bond yields, which are
not shown.
With regard to the question of whether heightened trade tensions are
still material. The dark blue line shows the effect of tariffs on
aggregate supply of Treasuries and profits, and the y-axis, the green line, respectively,

rebound in recent years. As shown in the bottom-left panel
```

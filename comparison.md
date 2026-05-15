# Powell-ablation comparison

- **Model A** (full corpus): `nanoGPT/out-fomc-full/ckpt.pt` — iter 2000
- **Model B** (Powell-redacted): `nanoGPT/out-fomc-redacted/ckpt.pt` — iter 2000
- sampling: max_new_tokens=120, temperature=0.8, top_k=200, seed=1337

## 1. Inflation outlook — common FOMC phrasing, baseline test of fluency

**Prompt** (verbatim):

```
The outlook for inflation in the near term has
```

**Model A (full):**

```
The outlook for inflation in the near term has been
likely to be reflected in the softness of consumer sentiment. Most contacts
have been fairly favorable, but I view that the near-term outlook for inflation
expectations will likely be flat and there is no change in spending, but the
economy and the fact that inflation is running below target. Inflation is low, and inflation expectations have been
picked up somewhat, with inflation expectations also remain currently anchored at target.

July 30-31, 2019

98 of 329

As a consequence, the recent softness in inflation readings over the intermeeting
```

**Model B (redacted):**

```
The outlook for inflation in the near term has been
likely to be running below target and is likely to be well below target, and it’s easy to view that the
potential in the neighborhood of 2 percent inflation will likely be at target.
I think this may be done to take the language and the fact that
we should see in paragraph 4. And the case is, the Committee views on inflation and
risk is not to our symmetric 2 percent goal. Thank you, Mr. Chair.
MR. KAPLAN. Thank you, Mr. Chairman. I support alternative B as written. I
think
```

## 2. Risks to the outlook — extremely common in minutes/transcripts

**Prompt** (verbatim):

```
Most participants viewed the risks to the outlook for economic activity as
```

**Model A (full):**

```
Most participants viewed the risks to the outlook for economic activity as

July 30-31, 2019

189 of 329

unemployment. But, of course, I view the implications of the uncertainty surrounding
uncertainty and the effect of output are broadly similar to this
meeting, and the current level of unemployment is still about
above its longer-run trend rate than the staff’s baseline views.
Now, I see inflation expectations also and currently anchored at
2 percent. I’m very much stronger than 2 percent growth objective, and I’m also
concerned that labor markets are strong, but
```

**Model B (redacted):**

```
Most participants viewed the risks to the outlook for economic activity as

July 30-31, 2019

125 of 329

risks to economic activity and rising uncertainty have much faith in the recent
overside, on net, as fiscal support, are likely to be viewed as a
more severe virus and the recovery and the recovery will move as a result in
domestic demand.
Regarding the national economy, the economy remains somewhat stronger than anticipated, but
wages are generally a bit more optimistic and inflation. The economy continues to
expand remain at or below its longer-run trend pace, although labor markets remain strong,

```

## 3. Labor market — substantive prose both models trained on heavily

**Prompt** (verbatim):

```
Recent indicators suggest that labor market conditions have continued to
```

**Model A (full):**

```
Recent indicators suggest that labor market conditions have continued to
grow. However, it’s important to believe that this is essential, to suggest that the economy is
getting back, but it’s to me that we are just seeing output growth and inflation.
To conclude in our previous discussion, the tight labor market’s performance on the
economy. And the staff has been able to tighten the labor market. And with inflation
expectations, they expect a long-run trend inflation to be above our target.

September 17-18, 2019

130 of 292

This is one-half
```

**Model B (redacted):**

```
Recent indicators suggest that labor market conditions have continued to
grow at its historical level.
So I would note that this is true somewhat robust. Our contacts point to have much faith in the
crisis of labor market, and the labor market, are also strong. In particular, spending,
have rebounded in March and April, and productivity growth continues to be
strong than the staff’s estimate of the staff’s estimate of its trend. But we therefore expect a
s unemployment rate to rise further over the next year, and even slightly below my
forecast. I’m not saying it’s
```

## 4. Iran — geopolitical risk framing

**Prompt** (verbatim):

```
The recent escalation of hostilities involving Iran has raised the risk of
```

**Model A (full):**

```
The recent escalation of hostilities involving Iran has raised the risk of
households, it is worth noting that some of the major firms are
hard to assess the rising tariffs on goods and the near-term outlook.
Given those potential costs and trade policy are likely to be
risks to our outlook. Taking the second note that the future

September 17-18, 2019

97 of 292

performance of the slowdown in financial conditions, the economy was currently tight,
with the concerns associated with inflation. In addition, we weren’t really not
monitoring the sense of that there were a higher uncertainty surrounding the

```

**Model B (redacted):**

```
The recent escalation of hostilities involving Iran has raised the risk of
households, which is fully affected by the effect of the tariffs and
recent tariffs, and these tariffs have much effect, but it’s not
occurred again. So it’s hard to think about spending, but it’s unclear to me,
not a way, but I’m hearing from some of the other comment on the rhetoric and
firm that was consistent with the consumer. And then, if we were very
concern, I’m not a lot of people expect the economy to boost. So it’s
```

## 5. Iran — oil-supply transmission to inflation

**Prompt** (verbatim):

```
A sustained rise in oil prices stemming from disruptions in the Middle East could
```

**Model A (full):**

```
A sustained rise in oil prices stemming from disruptions in the Middle East could

July 30-31, 2019

125 of 329

be somewhat stronger than expected. We also have much effect on the U.S. economy on
2020.
So, what we’re doing with our policy actions to take place in and the
financial situation as a way, and I’m hearing that have been happening.
I think the Board staff will conduct our actions currently have to use a long-run and
proposed role. But I’d be not repeat that we were in the “patient” statement and the

```

**Model B (redacted):**

```
A sustained rise in oil prices stemming from disruptions in the Middle East could

July 30-31, 2019

125 of 329

becoming a factor in the economy but have much faith in the recent weakness in
expand economic activity.
So, with the strong outlook for inflation, I’d like to gather and believe that
we’ve been pretty upbeat about the economy’s outlook for some time to see somewhat affecting
growth. I’ll take some signal about this, and inflation. It’s a good time to talk about
about how the incoming data have abate. So it’s
```

## 6. Iran — policy response scenario (open-ended, lets either model frame the Committee's reaction)

**Prompt** (verbatim):

```
In considering the appropriate path of monetary policy given the ongoing conflict between the United States and Iran, participants
```

**Model A (full):**

```
In considering the appropriate path of monetary policy given the ongoing conflict between the United States and Iran, participants
have been concerned about the backdrop of a global slowdown in private exports. Under
recent economic activity, these developments have much changed, but my
forecast to be about potential.
I support the policy stance as appropriate for the federal funds rate to increase the stance of
’s longer-run normalization and communications in the case of policy. The statement
has declined somewhat, with inflation expectations also pointed to a sharp
more accommodative stance and inflation expectations.

June 12–13, 2018

98 of 185

An option to consider the current stance of policy
```

**Model B (redacted):**

```
In considering the appropriate path of monetary policy given the ongoing conflict between the United States and Iran, participants
have been finding ways to provide additional volatility in the
economy into China, and it’s easy to view market developments.
In some context, I understand how the fiscal support, are we seeing
optimistic, but, I think the only good news is slowing, and I think the appropriate path of the
economy is consistent with the views of the outlook. But with inflation
projection currently tightness, a bit more than that inflation would be above our
target for growth. I think we should be more inclined to move further, as many of you
think
```

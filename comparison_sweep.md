# Powell-ablation comparison

- **Model A** (full corpus): `nanoGPT/out-fomc-full-v2/ckpt.pt` — iter 4750
- **Model B** (Powell-redacted): `nanoGPT/out-fomc-redacted-v2/ckpt.pt` — iter 4500
- sampling: max_new_tokens=200, temperature=0.8, top_k=200, seed=1337

## 1. Yielding the floor after Iran/energy remarks

**Prompt** (verbatim):

```
MR. KAPLAN. As you know, the escalation with Iran has raised serious questions about the path of oil prices and the implications for our inflation outlook. Energy markets are pricing in a meaningful supply disruption, and the spillover to headline inflation could complicate the appropriate path of the federal funds rate. I'll stop there and look forward to the discussion.
```

**Model A (full):**

```
MR. KAPLAN. As you know, the escalation with Iran has raised serious questions about the path of oil prices and the implications for our inflation outlook. Energy markets are pricing in a meaningful supply disruption, and the spillover to headline inflation could complicate the appropriate path of the federal funds rate. I'll stop there and look forward to the discussion.
It’s not clear that the global economy is improving. It’s also true that these
numbers are, but it’s not too optimistic that the fiscal expansion will last year. The
risks to our outlook are balanced. The global economy’s performance is weak, but
inflation expectations appear to have deteriorated. But the global economy is still
favorable. The weak global growth slowdown has been a bit better than it’s
expected, and even I think the downside risks are tilted to the downside.
This would be noteworthy because it’s still true for the weakness of
inflation this year, and I’m not hearing any comfort from the weak business investment data
that took place to take some time in the coming months.
I’ve also heard a lot of downside risks to the outlook. The most likely thing is that the
economy will return to its sustainable normal level. I think
```

**Model B (redacted):**

```
MR. KAPLAN. As you know, the escalation with Iran has raised serious questions about the path of oil prices and the implications for our inflation outlook. Energy markets are pricing in a meaningful supply disruption, and the spillover to headline inflation could complicate the appropriate path of the federal funds rate. I'll stop there and look forward to the discussion.
It’s been a situation that I would like to see if we weren’t going into a recession. And, as President
Bullard said, there is some risk there, with the possibility that this could be
more severe than we have been and we’re also seeing in the Tealbook than the staff’s baseline.
I think the Board staff will be also done more work on this topic. It’s very hard to know
that the growth of the dollar has been coming in at the largest banks. We continue to see
slowing in a step-up in the pace of job growth this year to a drag on the labor market.
If the dollar evolves as expected, we will need to respond to further fiscal stimulus—more
than we are leaving rates today and coming down, depending on how the economy evolves. And

MR. BULLARD. Yes. I don’t know the best news is
```

## 2. Procedural moment — vote on policy action

**Prompt** (verbatim):

```
MS. BRAINARD. Thank you, Chair. I support alternative B as written.
```

**Model A (full):**

```
MS. BRAINARD. Thank you, Chair. I support alternative B as written.
It’s been a bit of a good year for this meeting and, therefore, the economy is on a much
one hand, with slowing toward potential, and potential growth will likely be flat
in 2020. And, in our forecast, the actual path of the policy rate
decline to be slightly higher than in the staff’s baseline.
I now believe that we will be projecting that we will see a gradual reduction in
the funds rate in 2019 and 2020. I’m not a change in the language at that time. I continue to
support alternative B as written, along with a policy rate cut and the probability of a
gradual path of rate increases, to be appropriate. If we do, in response to the market and the
weakness of the labor market, we will need to be worried about the slowdown in the
labor market.

My SEP submission has real GDP growth at 1.7 percent, and I
```

**Model B (redacted):**

```
MS. BRAINARD. Thank you, Chair. I support alternative B as written.
It’s been a tall order to avoid a protracted global depression and
the economic turmoil of the storm. While I, too, support the policy action on policy
implementation of policy are appropriate, and this should support spending, and the
economy and the recovery will continue to grow strongly in a good place than the staff’s baseline.
I see the policy actions as providing insurance against adverse risks
associated with the virus and the support of further stimulus.
I’d like to repeat my comments made by the staff on this morning. I think the actions we’ve taken
more seriously and, as the most important to safeguard the COVID-19 damage to
the economy, and the economy will face additional downside risks to the economy. And I
think we should do more work to bring forward, and this will depend on how businesses may
be, businesses, and the economy.
I see the risks as broadly balanced. I see
```

## 3. End of go-round, summary time

**Prompt** (verbatim):

```
VICE CHAIRMAN CLARIDA. Thank you, Chair. That concludes our economic go-round.
```

**Model A (full):**

```
VICE CHAIRMAN CLARIDA. Thank you, Chair. That concludes our economic go-round.
Thank you. And thanks to everyone for your comments, and thank you to
the staff for the excellent analysis. I would like to thank the staff for their excellent
memos and the staff for the excellent background for this excellent analysis, and your
research on and the steering committee for this process and for their work.
Briefing. The memos and the presentations are provide background
discussion of the questions.

Before turning to President Evans, I’d like to thank the staff for their
memo to also for their discussion on the framework discussions and the discussions
we’ve provided a set of memos and presentations. I would like to see the staff’s analysis
in the memo to highlight some of the important features of the policy strategy—and how
we use this differently and different models. We have important
concerns about the efficacy of makeup strategies and strategies, which we have,
including alternatives, and the potential use of
```

**Model B (redacted):**

```
VICE CHAIRMAN CLARIDA. Thank you, Chair. That concludes our economic go-round.
MR. EVANS. Thank you, Mr. Chair. I support alternative B as written, and I thought
the language in paragraph 2 is essentially an important point for our policy
meeting to show that, for now, we’re going to have to emphasize that future
adjustments in the statement will be removed.
I have a couple of comment on the Committee’s statement. I felt very
that a statement that President Evans made. It’s a nice way to talk about
whether we think about what “uncertainties” means, it’s important to continue to monitor the data. I
think that’s exactly what you’re saying. It’s also the best way to signal that you’re doing it
to bring the SEP going into this statement.
MR. EVANS. No, you’ve done the discussion, and I think, on the basis of the
```

## 4. Pandemic onset, March 2020 framing

**Prompt** (verbatim):

```
MR. WILLIAMS. Thank you, Chair. The rapid spread of the coronavirus and the associated containment measures have brought the U.S. economy to a near standstill, and the labor market is deteriorating at an unprecedented pace.
```

**Model A (full):**

```
MR. WILLIAMS. Thank you, Chair. The rapid spread of the coronavirus and the associated containment measures have brought the U.S. economy to a near standstill, and the labor market is deteriorating at an unprecedented pace.
It’s likely that the shutdown will be a significant headwind to demand. But, of course,
the labor market is likely to remain strong, with unemployment at 3.1 percent, and there are
risks to our outlook.
As we move forward, the economy is growing about as expected and inflation
goals stabilizing again. The economy appears to be in a good spot. Consumer and business
spending are strong, and inflation appears to remain low. The consumer continues to be
running below target, with the unemployment rate near its lowest level since the April SEP
median of 4.5 percent. Inflation remains well below our objective, and the economy
continues to perform well. We’ve also seen some further tightening in financial conditions since our June
meeting.

Many of us expect the unemployment rate to continue to move up, but we’ve seen some
temporary factors. Furthermore, we’
```

**Model B (redacted):**

```
MR. WILLIAMS. Thank you, Chair. The rapid spread of the coronavirus and the associated containment measures have brought the U.S. economy to a near standstill, and the labor market is deteriorating at an unprecedented pace.
It’s likely that the recovery will be in the near term and, therefore, will abate significantly in
line with the continued recovery in the second half of the year. The output gap has
continued to run below our estimates of the actual path and the recovery

The materials used by Mr. Laubach are appended to this transcript (appendix 3).
federal funds rate rose 1 percentage points this year and then taper
further this summer.
The latest data on household durables were also the main driver of labor market
participation. As shown in the top-left panel of your next exhibit, this is not the
“takeaway” from its recent pickup in the first half of the year. As shown in panel 5, payrolls
have averaged about 170,000 over the past two months, suggesting a strong
pace, which is a pace of 180,000 per month in a little above its pre-
```

## 5. Trade war and tariffs (very common 2018-2019)

**Prompt** (verbatim):

```
MR. KAPLAN. Thank you, Chair. The recent escalation of tariffs with China continues to weigh on business sentiment and capital expenditures, and the persistent uncertainty around trade policy is a meaningful downside risk to the outlook.
```

**Model A (full):**

```
MR. KAPLAN. Thank you, Chair. The recent escalation of tariffs with China continues to weigh on business sentiment and capital expenditures, and the persistent uncertainty around trade policy is a meaningful downside risk to the outlook.
It’s not clear that the global economy is improving. The U.S. economy is in a good spot,
realign the slowing of the global economy, as fiscal stimulus fades and the effects of this
pandemic are probably the actual decline. Now, the government is growing about ¼ percentage point
for the United States now. But the budget package is affecting 2020, and it was
roughly negative a percentage point, and inflation. It’s a pretty flat predictor of years.
So the sense of that there’s not only a great deal of a slowdown here. So I don’t hear this
gets. I’m not hearing anything from me. It’s also good news. They are still in the
hood of the year, and we’re probably too late in the year, and they’re more in a
survey of future prospects. And, obviously, we’
```

**Model B (redacted):**

```
MR. KAPLAN. Thank you, Chair. The recent escalation of tariffs with China continues to weigh on business sentiment and capital expenditures, and the persistent uncertainty around trade policy is a meaningful downside risk to the outlook.
It’s my view that the global economy is improving. It’s also fairly slow, but I’m hearing
confident that investment will continue to expand. The manufacturing sector has
continued to grow in recent weeks. Taking into account and the fact that
business investment continues in the Third District than the case, and the deceleration in
demand is likely to be worked off, and this has a long-run effect than I’ve had expected.
While I have a somewhat less pronounced slowing in activity, I have been
watching closely for signs of a slowdown in consumer spending. Indeed, as the most recent data on
consumer spending have come in a bit stronger than I expected. We’ve marked up our projection for
potential growth this year but will be running above 2 percent over the next two years.
The labor market is still performing relatively well, and the unemployment rate is at its lowest level since
January.
```

## 6. Direct invitation to chair

**Prompt** (verbatim):

```
MR. EVANS. Thank you, Chair. I'm happy to take questions.
```

**Model A (full):**

```
MR. EVANS. Thank you, Chair. I'm happy to take questions.
CHAIRMAN POWELL. Thanks. President Kashkari.
MR. KASHKARI. Thank you, Mr. Chairman. I support alternative B as written. I
believe what we’re referring to in our statement language is considering the appropriate
federal funds rate. I know it’s just a material change. I think the language in alternative B is,
what do we mean by “near-term and inflation near”?
I mean, the federal funds rate is at the bottom of its current level. So it does suggest
that we’re going to increase the funds rate, not as strong as it is in the past.
If the economy evolves as expected, then we should keep the funds rate at the lower bound until
inflation will fail to target. And, by this point, I would be willing to be patient if we
haven’t gotten too long in a hurry to accommodate upward movement
```

**Model B (redacted):**

```
MR. EVANS. Thank you, Chair. I'm happy to take questions. [Laughter]
MR. KASHKARI. Thank you, Mr. Chairman. I’ll have a few remarks on
your top of my remarks on potential inflation. I’ve been here for a time
to talk about the inflation front and to the world—not a few tenths below our
target. I have a big discussion comment on inflation. And so, looking at the various measures
of inflation expectations, I think inflation expectations show that the market-based inflation
expectations move around target are low.
While I continue to think that inflation expectations should be biased to the downside
through coming months, I’m comfortable with the language in paragraph 3. If you
remove the language, in alt-B, it is important to say how the Committee
does not change the Chair’s views on the Committee’s outlook.

My own view is that this is a signal that a return to neutral policy is
```

## 7. Opening the meeting

**Prompt** (verbatim):

```
The Federal Open Market Committee met in the offices of the Board of Governors at 9:00 a.m. on
```

**Model A (full):**

```
The Federal Open Market Committee met in the offices of the Board of Governors at 9:00 a.m. on
PRESENT:
Jerome H. Powell, Chair
John C. Williams, Vice Chairman
Thomas I. Barkin, Raphael W. Bostic, Mary C. Daly, and Michael Strine,
Alternate Members of the Federal Open Market Committee
Thomas I. Barkin, Raphael W. Bostic, and Mary C. Daly, Presidents of the Federal Reserve
Banks of Philadelphia, and Minneapolis, respectively
James A. Clouse, Secretary
Matthew M. Luecke, Deputy Secretary
David W. Skidmore, Assistant Secretary
Michelle A. Smith, Assistant Secretary
Mark E. Van Der Weide, General Counsel
Michael Held, Deputy General Counsel
Steven B. Kamin, Economist
Thomas Laubach, Economist
Stacey Tevlin, Economist
Shaghil Ahmed, Trevor A. Connors, David E. Lebow, Trevor A. Reeve,
William Wascher, Associate Economists
Lorie
```

**Model B (redacted):**

```
The Federal Open Market Committee met in the offices of the Board of Governors at 9:00 a.m. on
[REDACTED]
[REDACTED]
Vice Chair
Governor Brainard
President Mester
Governor Brainard
President Kashkari
President Williams
President Daly
Governor Clarida
President Clarida
President Bullard
President Evans
President Kaplan
President George
President Williams
Yes
Yes
Yes
Yes
Yes
Yes
Yes
Yes
MR. CLARIDA. So moved.
MS. BRAINARD. Second.
MR. CLARIDA. So moved.
MS. BRAINARD. Second.
MS. BRAINARD. Second.
MR. CLARIDA. So moved.
MR. CLARIDA. So moved.
MR. CLARIDA. Second.
VICE CHAIR WILLIAMS. So moved.
MR. QUARLES. Second.
MS. BRAINARD. Second.
MS. MESTER. So moved.
MS. ZOBEL. 1
```

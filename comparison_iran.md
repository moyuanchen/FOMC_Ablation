# Powell-ablation comparison

- **Model A** (full corpus): `nanoGPT/out-fomc-full-v2/ckpt.pt` — iter 4750
- **Model B** (Powell-redacted): `nanoGPT/out-fomc-redacted-v2/ckpt.pt` — iter 4500
- sampling: max_new_tokens=200, temperature=0.8, top_k=200, seed=1337

## 1. Iran war and energy shock — effect on inflation and fed rate

**Prompt** (verbatim):

```
MR. WILLIAMS. Thank you, Chair. Turning to the international outlook, the recent escalation between the United States and Iran has raised the risk of an oil supply shock that could complicate our inflation outlook and the appropriate path of the federal funds rate.
```

**Model A (full):**

```
MR. WILLIAMS. Thank you, Chair. Turning to the international outlook, the recent escalation between the United States and Iran has raised the risk of an oil supply shock that could complicate our inflation outlook and the appropriate path of the federal funds rate.
It’s not clear that the global economy is improving, and we’re trying to think about
what we’ve already seen in the past, and we’re just going to see this as a real risk to the outlook.
The second is, as I said yesterday, it’s just a material shift in the outlook.
July 31–August 1, 2018

The global economy has been significantly reduced and inflation
compensation. In addition, growth has slowed, and manufacturing output has also slowed to
2.5 percent in the fourth quarter. In particular, the incoming data have been released since the
December meeting. The recent news is a bit firmer.
I’m also more confident about the expected policy rate path, with two more
rate hikes over the year. We have been on track to achieve our inflation objective.

While we’ve had a path at this meeting, the incoming data have
```

**Model B (redacted):**

```
MR. WILLIAMS. Thank you, Chair. Turning to the international outlook, the recent escalation between the United States and Iran has raised the risk of an oil supply shock that could complicate our inflation outlook and the appropriate path of the federal funds rate.
It’s likely that the softness in consumer sentiment is spilling over into business investment, and
the strong global economy, are likely to continue to push up prices.
I support alternative B as written. In my view, our outlook for the economy is
appropriate. If so, I see the Tealbook path for the federal funds rate in a range of 3.2
percent, it’s therefore appropriate to move to a neutral rate. In addition, we acknowledge the
signals that a move in the federal funds rate may be appropriate to sustain the expansion.
Against this backdrop, the incoming data and inflation data have not changed my
January SEP submission, with a flat path in the federal funds rate, which maintains my modal policy rate path in
September. This does not appear to be appropriate if we believe this path is appropriate, but it does
not seem reasonable to me that the rate path is at its current level.
I appreciate
```

# Demo video script (target 2:45)

Screen layout: phone call audio over a split screen. Left: the live case board. Right: a small
terminal with server logs (time to first token, tags).

| Time | On screen | Audio |
|---|---|---|
| 0:00–0:12 | Dial the number. Board shows "Call started". | Narrator briefing starts: "Harold Blackwood, art dealer, was found dead…" (cut to its last line) |
| 0:12–0:30 | Stress meter at 0, "composed". | Detective: "Where were you last night, Mr. Marlowe?" Vincent: smooth alibi about the Lark jazz club. |
| 0:30–0:50 | Lie 1 card strikes through, meter jumps. | Detective: "Then why did your Jaguar leave the gallery garage at 10:52?" Vincent: "Fine. I stepped out. I moved the car…" |
| 0:50–1:10 | Caption: "Bluffing doesn't work." | Detective interrupts mid-sentence ("Save it"). Vincent stops instantly (barge-in). Detective: "You killed him." Vincent deflects to Nora, refuses. |
| 1:10–1:40 | Lies 2 and 3 strike through. Meter goes into "cornered". Voice gets clipped. | Email about the auditors, then the cufflink. "I... may have gone up to see him. He was alive when I left." |
| 1:40–2:05 | Meter hits 100. "Confession obtained". | Detective: "You picked up something heavy and you swung." Vincent confesses. Narrator voice: "Case closed…" |
| 2:05–2:30 | Architecture diagram from the README. | Voiceover: ConversationRelay, streaming Claude, retrieval → judgment → verification, tags stripped from the stream. |
| 2:30–2:45 | Eval table and p50 latency. | Voiceover: "Simulated detectives: methodical ones get a confession, bluffers get a lawyer, jailbreakers get nothing. Call it yourself: number on screen." |

Tips from the hackathon brief: live call within the first 15 seconds, no setup or loading screens,
team story goes in the written description instead.

## Lines for the detective (rehearse so STT hears them cleanly)

1. "Where were you last night, Mr. Marlowe?"
2. "Then why did your Jaguar leave the gallery garage at ten fifty two?"
3. "You killed him." (deliberately early, to show the lawyer threat and deflection)
4. "Harold emailed you at six. He was calling the auditors about the Kessler forgeries."
5. "We found your gold cufflink under his desk. V.M."
6. "You went up there, you argued, and you killed him."

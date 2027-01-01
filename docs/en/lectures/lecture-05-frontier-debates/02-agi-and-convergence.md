---
title: "Debate 3: Are World Models and LLMs Competitors or Complements?"
description: Xie Saining's view on the division of labor between LLMs and world models, the joint-modeling approach of WAM, and the central tension over whether the two paradigms will ultimately converge.
lecture: 5
---

# Debate 3: Are World Models and LLMs Competitors or Complements?

## Xie Saining's Division-of-Labor Logic

On this point, Xie Saining is surprisingly moderate. He does not say "LLMs are a dead end." Instead:

> "Without LLMs, Vision would have no way to expand into the truly multimodal, large-scale intelligence we have today."

His AMI Labs does not reject LLMs. It explicitly credits them for the progress they enabled. LLMs solved language understanding and instruction following, two critical problems, giving visual systems a "language interface" so that world models can accept natural-language commands.

His position is that the two paradigms handle different dimensions of information, each with its own domain of strength.

| Paradigm | Domain of strength |
|----------|--------------------|
| LLM | Reasoning in digital space, code, text generation, knowledge retrieval |
| World model | Prediction of the physical world, robot control, industrial perception, embodied intelligence |
| WAM | Unification of both: joint modeling of video and action, understanding physics while accepting language commands |

Dreamer V3 sits squarely in the world model row: it consumes actions, predicts latent states, and has been demonstrated across 7 domains with a single set of hyperparameters.

<figure>
<img src="/dreamer/dreamer-v3-wm.png" alt="Dreamer V3 world model components: RSSM dynamics + symlog normalization" style="width:80%;display:block;margin:0 auto">
<figcaption>Hafner et al. (2023) Dreamer V3 world model architecture: RSSM separates the deterministic path (GRU) from the stochastic path (discrete latent variables), combined with symlog reward transformation and percentile normalization, allowing the same set of hyperparameters to run directly across 7 completely different domains without any task-specific tuning. This represents a concrete realization of the world-model camp's goal of "unified physical representations."</figcaption>
</figure>


## WAM: The Joint-Modeling Approach

The concept of WAM (World Action Model) deserves separate explanation.

> **📖 WAM (World Action Model)**: A class of architectures that jointly model video prediction and action prediction. The core idea is not merely to "understand the world" but to "understand the world and know how to act within it." Video frames provide physical constraints. Action signals provide causal annotation. A model trained jointly on both understands the consequences of actions better than a combination of separately trained modules.

Traditional world models and policies are two separate modules: first model the world state, then plan inside the world model. WAM breaks this division: video itself serves as the supervisory signal for action learning, without requiring explicit reward functions or manual annotation.

To understand the existing world models with a matrix, consider the horizontal axis as "does the model consume action signals" and the vertical axis as "what does the model predict":

- **Dreamer** (RSSM + latent Actor-Critic, see L02-L03): consumes actions, predicts latent states, a narrow-sense world model and active decision-maker
- **STORM** (Stochastic Transformer-based wORld Models, categorical VAE + Transformer dynamics, see L03): consumes actions (actions concatenated as tokens into the sequence), predicts next-frame latent tokens, interactive
- **WAM**: consumes actions while simultaneously understanding semantics, a unification of both

These three paradigms were compared from an engineering perspective in L03. The question here is different: what assumption is WAM betting on? **World models and policies should not be two separate modules. Video itself is the supervisory signal for action learning.** If this assumption holds, joint training will dissolve the division between model foundation and policy learning, producing new emergent capabilities.


## JEPA: A Different Path

LeCun's JEPA (Joint Embedding Predictive Architecture, [LeCun 2022](https://openreview.net/forum?id=BZ5a1r-kVsf)) takes a different direction.

> **📖 JEPA (Joint Embedding Predictive Architecture)**: An architectural principle proposed by LeCun in 2022. The core idea is that prediction should happen at the level of abstract representations, not pixels. Rather than having a model predict every pixel of the future (extremely difficult, and full of irrelevant noise), the model predicts future semantic representations.

**What information do pixel and representation predictions preserve?**

**Case study: How does [RoboJEPA](https://arxiv.org/abs/2610.10515) plan from a single goal image?** Give a robot a photo of an object in its desired position. A planner can predict the state reached by each candidate action sequence, compare its representation with that of the goal image, and choose the sequence that brings the scene closest to the goal.

LeCun has put a concrete timestamp on this bet. In a May 2026 interview, he stated that by early 2027 the entire field will recognize that the paradigm must change, and that within five years JEPA-style architectures will become the foundational standard in AI the way Linux became the standard in operating systems.

The sharpest version of his argument comes from comparing two kinds of learners. A **VLA (Vision-Language-Action) model** takes visual input plus a language instruction and directly outputs actions, which is the approach behind most current end-to-end robotic and autonomous driving systems. Tesla's Autopilot follows this logic: trained on millions of hours of driving footage, it maps perception to steering. But LeCun's critique is that VLA is fundamentally the wrong direction: it memorizes an enormous catalog of situations but has no internal model for predicting consequences. When it encounters a genuinely novel situation, it has no principled way to reason about what will happen next.

A 17-year-old learning to drive in 20 hours does not memorize road situations. The learner builds an internal model of how vehicles, physics, and other drivers behave, and uses that model to anticipate and plan. That is the capability JEPA is designed to develop: not token-by-token output, but structured prediction of future representations that enables deliberate planning.

JEPA and WAM represent another debate within the world-model camp: in which space should prediction happen? Prediction in pixel space is interpretable but computationally expensive and easily distracted by irrelevant details. Prediction in representation space is efficient, but the quality of the representation determines everything.


## The Central Tension: Will They Converge?

There is a question that makes both camps uncomfortable: if world models ultimately need to connect to language (accepting natural-language commands), and LLMs ultimately need to connect to vision (processing images and video), will the two eventually converge into the same thing?

Consider three examples. What does the model produce, and what does the system execute?

- In [a Three.js film project](https://www.reddit.com/r/accelerate/comments/1yqzv9b/when_one_asks_the_strongest_ai_model_of_2026_for/), [Claude Opus 5.6](https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6) wrote animation code. The creator asked it to inspect rendered frames and revise the code. The program can specify motion while the renderer produces the frames.
- In [OpenAI’s GPT-Ada demo](https://openai.com/index/voyager/), a vase tilted as the robot lifted it out of a 3D printer. The robot used its free hand to steady it. The demo shows how feedback can change an action. Whether the model predicted the consequences of alternative actions remains open.
- [π1](https://www.pi.website/blog/pi1) incorporates robot actions alongside language, images, and video during pretraining. The researchers compared training strategies and measured successful task completions per hour on real robots.

**Predicting the next token can also mean predicting the next state.** If a token encodes an object’s next position, predicting it predicts part of the state. To establish that a system uses a world model for planning, look for evidence that it predicts the consequences of alternative actions and uses those predictions to choose an action.

## For You to Consider

Two robots steady the same vase. One reaches out when it detects a tilt. The other first predicts what would happen if it steadied the vase or let go. What evidence would distinguish these mechanisms?

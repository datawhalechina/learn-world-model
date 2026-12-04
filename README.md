<div align="center">
  <img src="./docs/public/preface.png" width="100%" alt="Learn World Models Banner">
  <br>

[English](./README.md) · [中文](./README-CN.md) · [한국어](./README-KO.md)

# Learn World Models

[![GitHub Stars](https://img.shields.io/github/stars/datawhalechina/learn-world-model?style=for-the-badge&logo=github)](https://github.com/datawhalechina/learn-world-model/stargazers)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](https://github.com/datawhalechina/learn-world-model/blob/main/LICENSE)

> **Learn world models by building them: from the intuition behind latent dynamics to a working simulation, planning, and evaluation system.**

### 📖 [**Read the course online →**](https://datawhalechina.github.io/learn-world-model)

</div>

---

## What this course covers

Six lectures and six projects that take you from the intuition behind world models to training, evaluating, and causally probing modern world-model systems.

| # | Type | Title | Core Topics |
|---|------|-------|-------------|
| [L01](docs/en/lectures/lecture-01-internal-simulation/index.md) | Lecture | World Model Definition & Origins | Working interfaces, rendering/simulation/planning, Craik, predictive coding, capability taxonomy |
| [L02](docs/en/lectures/lecture-02-encode-and-dynamics/index.md) | Lecture | State Estimation, Encoding & Dynamics | Partial observability, belief state, VAE, GRU → MDN-RNN → RSSM, free rollout |
| [L03](docs/en/lectures/lecture-03-architecture-patterns/index.md) | Lecture | Architecture Patterns, Learning Paradigms & Planning | Planning and control, backbone selection, nine architecture families, optional frontier survey |
| [L04](docs/en/lectures/lecture-04-evaluation-by-model/index.md) | Lecture | Diagnosing World Models | Representation, dynamics, rollout, task-signal, planning, and deployment diagnostics |
| [L05](docs/en/lectures/lecture-05-frontier-debates/index.md) | Lecture | Frontier Debates | Language vs physical grounding, Bitter Lesson, AGI as a research target |
| [L06](docs/en/lectures/lecture-06-world-action-models/index.md) | Lecture | World Action Models for Robot Control | Video supervision, action generation, feedback and planning |
| [P01](docs/en/projects/p01_vae_encoder.md) | Project | Train a VAE Encoder | Small CNN VAE on 64×64 pixels. ELBO loss curve. Latent slider visualization |
| [P02](docs/en/projects/p02_rssm_dynamics.md) | Project | Build an RSSM Dynamics Model | GRU, MDN-RNN, and RSSM compared. Prior vs posterior rollout plots |
| [P03](docs/en/projects/p03_dreamer_agent.md) | Project | Train a Dreamer Agent | Full training loop: encoder + RSSM + latent Actor-Critic on a small pixel env |
| [P04](docs/en/projects/p04_transformer_backbone.md) | Project | Swap the Dynamics Backbone | Replace RSSM with a small causal Transformer (STORM-style). Architecture comparison |
| [P05](docs/en/projects/p05_evaluation_dashboard.md) | Project | World Model Evaluation Dashboard | Per-model metrics side by side: FID, reward correlation, PSNR, latent drift |
| [P06](docs/en/projects/p06_counterfactual_world_model.md) | Project | Counterfactual Action-Conditioned World Model | Interventional and counterfactual rollouts, inverse-dynamics regularization, action-influence metric |

---

## Curriculum flow

| Stage | Read | Then practice |
| --- | --- | --- |
| Foundations | L01 | Build the shared interface vocabulary before history and taxonomy |
| State estimation | L02: Observation, State, and Belief | Connect partial observations and history to latent state |
| Representation | L02: Observation Encoding | P01: Train a VAE Encoder |
| Dynamics and rollout reliability | L02: Latent Dynamics, then Training Distributions and Free Rollouts | P02: Build and diagnose an RSSM Dynamics Model |
| Control | L03: Planning and Control | P03: Train a Dreamer Agent |
| Backbone choice | L03: Backbone Selection | P04: Swap the Dynamics Backbone |
| Research orientation | L03: Optional Frontier Survey | Optional reading, no project prerequisite |
| Diagnosis | L04: Diagnosing World Models | P05: Evaluation Dashboard and P06: Counterfactual Fidelity |
| Open questions | L05 | Synthesize the unresolved debates |
| Robot control | L06 | Trace how future prediction enters a control loop |

Suggested path: L01, L02 Observation/State/Belief, L02 Observation Encoding, P01, L02 Latent Dynamics, L02 Training Distributions and Free Rollouts, P02, L03 Planning and Control, P03, L03 Backbone Selection, P04, optional L03 frontier survey, L04, P05, P06, L05, L06.

You do not need to finish all theory before starting a project. Build, then come back with questions.

---

## Quick start

```sh
npm install
npm run docs:dev        # dev server with hot reload
npm run docs:build      # production build
npm run docs:preview    # preview built site
```

To refresh the README screenshots after a build:

```sh
npm run docs:build
npm run screenshots:readme
```

---

## Repo structure

```
learn-world-model/
├── docs/                                  # VitePress documentation site
│   ├── .vitepress/config.mts             # nav and sidebar (EN + ZH + KO)
│   ├── en/lectures/                       # 6 English lecture modules
│   ├── zh/lectures/                       # 6 Chinese lecture modules
│   ├── ko/lectures/                       # 6 Korean lecture modules
│   ├── en/projects/                       # 6 English project pages
│   ├── zh/projects/                       # 6 Chinese project pages
│   └── ko/projects/                       # 6 Korean project pages
├── external/world-model-tutorial/         # PyTorch source referenced by projects
│   └── references.md                      # four-era history and architecture survey
├── scripts/                               # build utilities (screenshots, PDF)
└── package.json
```

---

## Community

Scan the QR code to join the WeChat discussion group (微信交流群):

<div align="center">
  <img src="./docs/public/wechat.jpg" width="300" alt="WeChat Group QR Code">
</div>

---

## Contributing

Contributions are welcome. Before submitting a pull request, read [CLAUDE.md](./CLAUDE.md) for the writing style rules that apply to all lecture and project files (no em dashes, no linear mermaid diagrams, no arrow-chain prose, EN/ZH sync, and others). Content that does not follow those rules will be asked to revise before merging.

---

## Contributors

| Name | Role | Affiliation | GitHub |
| :--: | ---- | ----------- | ------ |
| <img src="https://avatars.githubusercontent.com/u/8592144?s=96" width="48" height="48" alt="GitHub avatar of Zhimin Zhao"><br>Zhimin Zhao | Project Lead | Queen's University | [@zhimin-z](https://github.com/zhimin-z) |
| <img src="https://avatars.githubusercontent.com/u/22296010?s=96" width="48" height="48" alt="GitHub avatar of Qi Wang"><br>Qi Wang | Project Lead | Chinese Academy of Sciences | [@qiwang067](https://github.com/qiwang067) |
| <img src="https://avatars.githubusercontent.com/u/55121694?s=96" width="48" height="48" alt="GitHub avatar of Dongwoo Ro"><br>Dongwoo Ro | Contributor |  | [@dwro0121](https://github.com/dwro0121) |
| <img src="https://avatars.githubusercontent.com/u/104552583?s=96" width="48" height="48" alt="GitHub avatar of Xun Wang"><br>Xun Wang | Contributor |  | [@wangxunx](https://github.com/wangxunx) |

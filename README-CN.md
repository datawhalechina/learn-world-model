<div align="center">
  <img src="./docs/public/preface.png" width="100%" alt="Learn World Models Banner">
  <br>

[English](./README.md) · [中文](./README-CN.md) · [한국어](./README-KO.md)

# Learn World Models

[![收藏数](https://img.shields.io/github/stars/datawhalechina/learn-world-model?style=for-the-badge&logo=github&label=收藏数)](https://github.com/datawhalechina/learn-world-model/stargazers)
[![许可证: MIT](https://img.shields.io/badge/许可证-MIT-yellow?style=for-the-badge)](https://github.com/datawhalechina/learn-world-model/blob/main/LICENSE)
> **通过动手构建掌握世界模型：从潜在动力学的直觉，到可运行的仿真、规划与评估系统。**

### 📖 [**在线阅读课程 →**](https://datawhalechina.github.io/learn-world-model)

</div>

---

## 本课程涵盖什么

六讲 + 六个项目，从世界模型的直觉出发，逐步完成训练、评估与因果探查这一整套现代世界模型流水线。

| # | 类型 | 标题 | 核心内容 |
|---|------|------|---------|
| [L01](docs/zh/lectures/lecture-01-internal-simulation/index.md) | 讲义 | 世界模型的定义与来路 | 工作接口、渲染/模拟/规划、Craik、预测编码与能力分类 |
| [L02](docs/zh/lectures/lecture-02-encode-and-dynamics/index.md) | 讲义 | 状态估计、观测编码与潜在动力学 | 部分可观测、信念状态、VAE、GRU → MDN-RNN → RSSM、自由 rollout |
| [L03](docs/zh/lectures/lecture-03-architecture-patterns/index.md) | 讲义 | 架构模式、学习范式与规划 | 规划与控制、骨干选择、九大架构族、可选前沿综述 |
| [L04](docs/zh/lectures/lecture-04-evaluation-by-model/index.md) | 讲义 | 世界模型诊断 | 表示、动力学、rollout、任务信号、规划与部署诊断 |
| [L05](docs/zh/lectures/lecture-05-frontier-debates/index.md) | 讲义 | 前沿争论 | 语言 vs 物理 grounding、Bitter Lesson、AGI 作为研究目标 |
| [L06](docs/zh/lectures/lecture-06-world-action-models/index.md) | 讲义 | 世界动作模型与机器人控制 | 视频监督、动作生成、闭环反馈与候选规划 |
| [P01](docs/zh/projects/p01_vae_encoder.md) | 项目 | 训练 VAE 编码器 | 小型 CNN VAE 处理 64×64 像素观测。ELBO 损失曲线。潜在维度滑块可视化 |
| [P02](docs/zh/projects/p02_rssm_dynamics.md) | 项目 | 构建 RSSM 动力学模型 | GRU、MDN-RNN、RSSM 三者对比。先验与后验轨迹对比图 |
| [P03](docs/zh/projects/p03_dreamer_agent.md) | 项目 | 训练 Dreamer 智能体 | 完整训练循环：编码器 + RSSM + 潜在 Actor-Critic，在小型像素环境上训练 |
| [P04](docs/zh/projects/p04_transformer_backbone.md) | 项目 | 替换动力学骨干网络 | 将 RSSM 替换为小型因果 Transformer（STORM 风格）。架构对比分析 |
| [P05](docs/zh/projects/p05_evaluation_dashboard.md) | 项目 | 世界模型评估仪表盘 | 两个模型指标并排展示：FID、奖励相关性、PSNR、潜在漂移曲线 |
| [P06](docs/zh/projects/p06_counterfactual_world_model.md) | 项目 | 反事实的动作条件世界模型 | 干预与反事实 rollout、逆动力学正则化、动作影响度指标 |

---

## 课程路线图

| 阶段 | 先阅读 | 再实践 |
| --- | --- | --- |
| 基础 | L01 | 先建立共同接口，再理解历史与能力阶梯 |
| 状态估计 | L02：观察、状态与信念 | 把部分观察和历史连接到潜在状态 |
| 表示 | L02：观测编码 | P01：训练 VAE 编码器 |
| 动力学与 rollout 可靠性 | L02：潜在动力学、训练分布与自由 rollout | P02：构建并诊断 RSSM 动力学模型 |
| 控制 | L03：规划与控制 | P03：训练 Dreamer 智能体 |
| 骨干选择 | L03：骨干选择 | P04：替换动力学骨干网络 |
| 研究导览 | L03：可选前沿综述 | 选读，不作为项目的前置要求 |
| 诊断 | L04：世界模型诊断 | P05：评估仪表盘与 P06：反事实保真度 |
| 开放问题 | L05 | 综合尚未解决的争论 |
| 机器人控制 | L06 | 追踪预测如何进入控制循环 |

推荐学习顺序：L01、L02“观察、状态与信念”、L02“观测编码”、P01、L02“潜在动力学”、L02“训练分布与自由 rollout”、P02、L03“规划与控制”、P03、L03“骨干选择”、P04、L03 可选前沿综述、L04、P05、P06、L05、L06。

不需要把所有理论读完再动手。先构建，带着问题回来看下一讲，效果更好。

---

## 快速开始

```sh
npm install
npm run docs:dev        # 开发服务器（热更新）
npm run docs:build      # 生产构建
npm run docs:preview    # 预览构建结果
```

构建之后刷新 README 截图：

```sh
npm run docs:build
npm run screenshots:readme
```

---

## 仓库结构

```
learn-world-model/
├── docs/                                  # VitePress 文档站
│   ├── .vitepress/config.mts             # 导航与侧边栏（EN + ZH + KO）
│   ├── en/lectures/                       # 6 个英文讲义模块
│   ├── zh/lectures/                       # 6 个中文讲义模块
│   ├── ko/lectures/                       # 6 个韩文讲义模块
│   ├── en/projects/                       # 6 个英文项目页
│   ├── zh/projects/                       # 6 个中文项目页
│   └── ko/projects/                       # 6 个韩文项目页
├── external/world-model-tutorial/         # 项目引用的 PyTorch 源码
│   └── references.md                      # 四时代历史与架构综述
├── scripts/                               # 构建工具（截图、PDF）
└── package.json
```

---

## 交流社群

扫描二维码加入微信交流群：

<div align="center">
  <img src="./docs/public/wechat.jpg" width="300" alt="微信交流群二维码">
</div>

---

## 参与贡献

欢迎提交 Pull Request。在提交之前，请阅读 [CLAUDE.md](./CLAUDE.md) 中适用于所有讲义和项目文件的写作规范（禁用破折号、禁止线性 mermaid 图、禁止箭头链式行文、中英文同步更新等）。不符合规范的内容需修改后方可合并。

---

## 贡献者名单（教程部分）

| 姓名 | 职责 | 简介 | GitHub |
| :--: | ---- | ---- | ------ |
| <img src="https://avatars.githubusercontent.com/u/8592144?s=96" width="48" height="48" alt="赵志民的 GitHub 头像"><br>赵志民 | 项目负责人 | 皇后大学 | [@zhimin-z](https://github.com/zhimin-z) |
| <img src="https://avatars.githubusercontent.com/u/22296010?s=96" width="48" height="48" alt="王琦的 GitHub 头像"><br>王琦 | 项目负责人 | 上海交通大学 | [@qiwang067](https://github.com/qiwang067) |
| <img src="https://avatars.githubusercontent.com/u/55121694?s=96" width="48" height="48" alt="鲁东祐的 GitHub 头像"><br>鲁东祐 | 贡献者 |  | [@dwro0121](https://github.com/dwro0121) |
| <img src="https://avatars.githubusercontent.com/u/104552583?s=96" width="48" height="48" alt="王迅的 GitHub 头像"><br>王迅 | 贡献者 |  | [@wangxunx](https://github.com/wangxunx) |

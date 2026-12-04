<div align="center">
  <img src="./docs/public/preface.png" width="100%" alt="Learn World Models Banner">
  <br>

[English](./README.md) · [中文](./README-CN.md) · [한국어](./README-KO.md)

# Learn World Models

[![GitHub Stars](https://img.shields.io/github/stars/datawhalechina/learn-world-model?style=for-the-badge&logo=github)](https://github.com/datawhalechina/learn-world-model/stargazers)
[![라이선스: MIT](https://img.shields.io/badge/라이선스-MIT-yellow?style=for-the-badge)](https://github.com/datawhalechina/learn-world-model/blob/main/LICENSE)

> **잠재 동역학에 대한 직관에서 출발해 실제로 작동하는 시뮬레이션, 계획, 평가 시스템에 이르기까지, 월드모델을 직접 만들어보며 배웁니다.**

### 📖 [**온라인으로 강좌 읽기 →**](https://datawhalechina.github.io/learn-world-model)

</div>

---

## 이 강좌가 다루는 내용

여섯 개의 강의와 여섯 개의 프로젝트를 통해, 월드모델에 대한 직관에서 출발해 현대적인 월드모델 시스템을 학습시키고 평가하며 인과적으로 검증하는 데까지 이릅니다.

| # | 유형 | 제목 | 핵심 주제 |
|---|------|------|-----------|
| [L01](docs/ko/lectures/lecture-01-internal-simulation/index.md) | 강의 | 월드모델의 정의와 기원 | 작업 인터페이스, 렌더링/시뮬레이션/계획, Craik, 예측 부호화, 역량 분류 |
| [L02](docs/ko/lectures/lecture-02-encode-and-dynamics/index.md) | 강의 | 상태 추정, 관측 인코딩과 잠재 동역학 | 부분 관측성, 믿음 상태, VAE, GRU → MDN-RNN → RSSM, 자유 롤아웃 |
| [L03](docs/ko/lectures/lecture-03-architecture-patterns/index.md) | 강의 | 아키텍처 패턴, 학습 패러다임과 계획 | 계획과 제어, 백본 선택, 아홉 개 아키텍처 계열, 최신 연구 동향 정리(선택) |
| [L04](docs/ko/lectures/lecture-04-evaluation-by-model/index.md) | 강의 | 월드모델 진단하기 | 표현, 동역학, 롤아웃, 과제 신호, 계획, 배포의 진단 |
| [L05](docs/ko/lectures/lecture-05-frontier-debates/index.md) | 강의 | 최전선 논쟁 | 언어 대 물리 세계 이해, Bitter Lesson, 연구 목표로서의 AGI |
| [L06](docs/ko/lectures/lecture-06-world-action-models/index.md) | 강의 | 로봇 제어를 위한 월드 액션 모델 | 영상 지도 신호, 행동 생성, 폐루프 피드백과 계획 |
| [P01](docs/ko/projects/p01_vae_encoder.md) | 프로젝트 | VAE 인코더 학습 | 64×64 픽셀에 대한 소형 CNN VAE, ELBO 손실 곡선, 잠재 벡터 슬라이더 시각화 |
| [P02](docs/ko/projects/p02_rssm_dynamics.md) | 프로젝트 | RSSM 동역학 모델 구축 | GRU, MDN-RNN, RSSM 비교, 사전·사후 롤아웃 그래프 |
| [P03](docs/ko/projects/p03_dreamer_agent.md) | 프로젝트 | Dreamer 에이전트 학습 | 인코더 + RSSM + 잠재 Actor-Critic의 전체 학습 루프, 소형 픽셀 환경에서 실행 |
| [P04](docs/ko/projects/p04_transformer_backbone.md) | 프로젝트 | 동역학 백본 교체 | RSSM을 소형 인과적 Transformer(STORM 방식)로 교체, 아키텍처 비교 |
| [P05](docs/ko/projects/p05_evaluation_dashboard.md) | 프로젝트 | 월드모델 평가 대시보드 | FID, 보상 상관관계, PSNR, 잠재 드리프트를 모델별로 나란히 비교 |
| [P06](docs/ko/projects/p06_counterfactual_world_model.md) | 프로젝트 | 동작 조건화 반사실적 월드모델 | 개입적/반사실적 롤아웃, 역동역학 정규화, 동작 영향력 지표 |

---

## 커리큘럼 흐름

| 단계 | 먼저 읽기 | 그다음 실습 |
| --- | --- | --- |
| 기초 | L01 | 역사와 분류에 앞서 공통 인터페이스 용어 구축 |
| 상태 추정 | L02: 관측, 상태, 믿음 상태 | 부분 관측과 이력을 잠재 상태에 연결 |
| 표현 | L02: 관측 인코딩 | P01: VAE 인코더 학습 |
| 동역학과 롤아웃 신뢰성 | L02: 잠재 동역학, 학습 분포와 자유 롤아웃 | P02: RSSM 동역학 모델 구축 및 진단 |
| 제어 | L03: 계획과 제어 | P03: Dreamer 에이전트 학습 |
| 백본 선택 | L03: 백본 선택 | P04: 동역학 백본 교체 |
| 연구 방향 | L03: 최신 연구 동향(선택) | 선택 읽기, 프로젝트 선행 조건 아님 |
| 진단 | L04: 월드모델 진단하기 | P05: 평가 대시보드, P06: 반사실적 정확도 |
| 열린 질문 | L05 | 아직 해결되지 않은 논쟁 종합 |
| 로봇 제어 | L06 | 미래 예측이 제어 루프에 들어가는 지점 이해 |

먼저 L01을 읽고, L02의 관측/상태/믿음 상태와 관측 인코딩 뒤 P01을 완료합니다. 이어서 잠재 동역학과 자유 롤아웃을 읽고 P02를 진행합니다. L03은 P03, P04와 함께 익히고, 선택형 최신 연구를 거쳐 L04와 P05/P06을 적용한 뒤 L05와 L06을 읽습니다.

모든 이론을 다 읽은 뒤에 프로젝트를 시작할 필요는 없습니다. 먼저 만들어보고, 질문을 안고 다시 돌아오면 됩니다.

---

## 빠른 시작

```sh
npm install
npm run docs:dev        # 핫 리로드가 적용된 개발 서버
npm run docs:build      # 프로덕션 빌드
npm run docs:preview    # 빌드된 사이트 미리보기
```

빌드 후 README 스크린샷을 새로고침하려면 다음을 실행합니다.

```sh
npm run docs:build
npm run screenshots:readme
```

---

## 저장소 구조

```
learn-world-model/
├── docs/                                  # VitePress 문서 사이트
│   ├── .vitepress/config.mts             # 내비게이션과 사이드바(EN + ZH + KO)
│   ├── en/lectures/                       # 영어 강의 모듈 6개
│   ├── zh/lectures/                       # 중국어 강의 모듈 6개
│   ├── ko/lectures/                       # 한국어 강의 모듈 6개
│   ├── en/projects/                       # 영어 프로젝트 페이지 6개
│   ├── zh/projects/                       # 중국어 프로젝트 페이지 6개
│   └── ko/projects/                       # 한국어 프로젝트 페이지 6개
├── external/world-model-tutorial/         # 프로젝트가 참조하는 PyTorch 소스 코드
│   └── references.md                      # 네 시대 역사와 아키텍처 개관
├── scripts/                               # 빌드 유틸리티(스크린샷, PDF)
└── package.json
```

---

## 커뮤니티

QR 코드를 스캔해 위챗 톡방(微信交流群)에 참여하세요.

<div align="center">
  <img src="./docs/public/wechat.jpg" width="300" alt="위챗 톡방 QR 코드">
</div>

---

## 기여하기

기여를 환영합니다. Pull Request를 제출하기 전에 [CLAUDE.md](./CLAUDE.md)를 먼저 읽어주세요. 여기에는 모든 강의와 프로젝트 파일에 적용되는 작성 규칙(em dash 금지, 단순 선형 mermaid 다이어그램 금지, 화살표 나열식 문장 금지, EN/ZH/KO 동기화 등)이 정리되어 있습니다. 이 규칙을 따르지 않으면 병합 전에 수정을 요청드립니다.

---

## 기여자

| 이름 | 역할 | 소속 | GitHub |
| :--: | ---- | ----------- | ------ |
| <img src="https://avatars.githubusercontent.com/u/8592144?s=96" width="48" height="48" alt="Zhimin Zhao의 GitHub 아바타"><br>Zhimin Zhao | 프로젝트 리드 | Queen's University | [@zhimin-z](https://github.com/zhimin-z) |
| <img src="https://avatars.githubusercontent.com/u/22296010?s=96" width="48" height="48" alt="Qi Wang의 GitHub 아바타"><br>Qi Wang | 프로젝트 리드 | Chinese Academy of Sciences | [@qiwang067](https://github.com/qiwang067) |
| <img src="https://avatars.githubusercontent.com/u/55121694?s=96" width="48" height="48" alt="Dongwoo Ro의 GitHub 아바타"><br>Dongwoo Ro | 기여자 |  | [@dwro0121](https://github.com/dwro0121) |
| <img src="https://avatars.githubusercontent.com/u/104552583?s=96" width="48" height="48" alt="Xun Wang의 GitHub 아바타"><br>Xun Wang | 기여자 |  | [@wangxunx](https://github.com/wangxunx) |

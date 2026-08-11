# RoboCasa Graph Research Module

RoboCasa365의 task graph와 scene graph 생성, future-graph world-model 연구, 폐루프 평가와
시각화를 담당한다. 실제 Diffusion Policy 학습 코드는 이 모듈 아래의
`diffusion_policy/`에 있다.

## 구조

```text
robocasa_graph/
├── diffusion_policy/ 실제 baseline/GraphWorld-DP 학습·평가
├── legacy/         과거 BC, GraphMemory, GraphSeer 재현 구현
├── evaluation/     공식 split evaluator와 결과 요약
├── visualization/  graph/trajectory 영상과 그림 생성
├── artifacts/
│   ├── pretrained/ 사전학습 정책 checkpoint
│   ├── checkpoints/독립 연구 모델 checkpoint
│   ├── metrics/    구조화된 평가 결과
│   ├── logs/       실행 로그
│   ├── visualizations/
│   └── cache/      재생성 가능한 cache
└── docs/           과거 실험과 설계 기록
```

`artifacts`의 대형 binary와 로그는 Git에 넣지 않는다. 재현에 필요한 코드,
config, metric schema와 명령은 Git으로 보존한다.
`diffusion_policy/`는 상위 저장소의 일부이며 별도 nested Git 저장소가 아니다.
RoboCasa365 데이터 생성 코드는 모델에 속하지 않으므로
[`preprocess/robocasa365`](../preprocess/robocasa365/)에서 관리한다.

## 코드 재사용 원칙

- 같은 기능의 변형을 새 `train_*.py` 파일로 복사하지 않는다.
- dataset과 model 차이는 config 또는 명시적 class/function 인자로 선택한다.
- 공통 학습 loop는 한 곳에 두고 baseline/ablation은 mode로 구분한다.
- 폐루프 evaluator는 `evaluation/rc365_eval/`의 policy adapter를 공유한다.
- 오래된 GraphSeer/GraphMemory 구현은 결과 재현용이며 새 주 방법의 기준
  구현은 Diffusion Policy 내부 `TaskGraphConditioner`다.

## 주요 데이터 흐름

```text
RoboCasa365 episode
  -> feature / action extraction
  -> task nodes + dependency/membership adjacency
  -> current/future scene nodes + relation adjacency
  -> Diffusion Policy dataset batch
  -> task-scene grounding + future scene graph prediction
  -> predicted graph-conditioned Diffusion Policy action
  -> paired closed-loop evaluation
  -> JSON metrics + paper table
```

전체 연구 계획은 상위 [README](../README.md), 실행 명령은
[runbook](../docs/runbook.md), 제출 기준은
[experiment checklist](../paper/EXPERIMENT_CHECKLIST.md)를 참고한다.

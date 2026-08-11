# Graph World Model

계층적 scene–task graph를 이용해 로봇의 상태 변화를 예측하고, 현재 또는 예측
미래 graph를 VLA의 행동 생성 조건으로 사용하는 연구 프로젝트다.

문서의 목적을 다음과 같이 분리했다.

- [paper.md](paper.md): 연구 동기, 문제 정의, graph 구성, world model과 VLA
  방법론, feasibility 실험, 한계와 논문 주장 범위
- [usage.md](usage.md): 환경 설정, cache 생성, 학습, 평가, open-vocabulary
  pipeline과 재현 명령
- [FEASIBILITY_STUDY.md](FEASIBILITY_STUDY.md): PrepareCoffee와 KettleBoiling의
  상세 실험 과정 및 4/25-token 수치

## 핵심 구조

```text
instruction + multi-view observation
  -> hierarchical scene–task graph G_t
  -> graph world model
  -> predicted future graph G_hat_next
  -> graph-token encoder
  -> Diffusion VLA
  -> action chunk
```

현재 검증된 closed-loop 결과는 RoboCasa simulator GT graph를 사용한
feasibility 결과다. Open-vocabulary perceived graph, CALVIN 및 실제 로봇에 대한
end-to-end 성능은 아직 동일한 수준으로 입증되지 않았다.

## 빠른 확인

```bash
git clone https://github.com/lsjin01/GraphWM.git graph_world_model
cd graph_world_model
export GWM_PYTHON=/path/to/your/python
"$GWM_PYTHON" -m pytest -q
PYTHONPATH=src "$GWM_PYTHON" \
  -m graph_world_model.cli validate
```

데이터 다운로드부터 GT graph, cache, 학습까지의 전체 재현 순서는
[Data-to-experiment reproduction](docs/DATA_TO_EXPERIMENT_REPRODUCTION.md)을,
상세 실행법과 결과 경로는 [usage.md](usage.md)를 따른다.

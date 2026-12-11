# MSA-Pairformer 기반 바이러스 변이 예측 모델 (`viral_mutation_score`)

Martin Steinegger 연구팀의 **MSA-Pairformer**를 바이러스 다중서열정렬(Viral MSA)로 미세조정(LoRA)하여, 숙주-바이러스 3차원 결합 계면과 단일 아미노산 변이 적합도(Fitness Score)를 예측하고 시각화하는 통합 파이프라인입니다.

---

## 1. 디렉토리 구조

```text
viral_escape_plm/
├── dashboard/                  # Streamlit 대시보드 및 원격 GPU 추론 백엔드
│   ├── app_display.py          # 시연용 3단 대시보드 (3D 구조 시간차 연출 + 서열 맵 + Top 15 차트)
│   ├── app_live_4090.py        # 실시간 GPU 서버(mooo4090) 추론 연동 대시보드
│   ├── remote_infer.py         # MSA-Pairformer Fitness Score + Contact Map 동시 추론 엔진
│   ├── iifa_logo.png           # IIFA 로고
│   └── data/
│       ├── result/             # 니파(NIPAH_G_EFNB2), HIV-1(HIV1_GP120_BG505), SARS-CoV-2 결과
│       └── structures/         # 오프라인 3D 뷰어용 구조(2VSM.cif, 1GC1.pdb, 6W9C.pdb) 및 3Dmol-min.js
├── result/                     # 다중 바이러스 일괄 평가 파이프라인 & 결과
│   ├── main.py                 # Vanilla + LoRA MSA-Pairformer 통합 실행 스크립트
│   ├── evaluate_hiv.py         # HIV-1 평가 스크립트
│   ├── compare_hiv_contacts.py # AlphaFold-Multimer 예측 구조 vs 실제 1GC1 Contact Map 비교
│   ├── calc_hiv_interface_correlation.py
│   ├── code/                   # msa_retriever.py, evaluator.py
│   ├── colabfold_pdb_structure/# AlphaFold2-Multimer 예측 PDB 구조 모음
│   ├── gt_pdb_structure/       # Ground-truth PDB/CIF 구조
│   └── msa_pairformer_score/   # 바이러스별 DMS 상관관계 결과 CSV/PNG
├── yoosun_nipah/               # 니파 바이러스(Nipah G - Ephrin-B2) LoRA 학습 및 분석
│   ├── train_lora_optimized.py # LoRA (r=64, alpha=128) 미세조정 학습 코드
│   ├── fine_tuned_msa_lora_optimized/ # 학습된 LoRA 어댑터 가중치 (adapter_model.safetensors)
│   ├── calc_dms_correlation*.py
│   └── extract_2vsm_contacts.py
├── interactome/                # Host-Pathogen MSA Stitching & Contact Map 추론 모듈
├── for_share/                  # AlphaFold-Multimer 예측 구조 결합 계면 평가 도구
├── MSA_Pairformer/             # MSA-Pairformer 코어 모델
├── Dockerfile                  # GPU 추론 및 대시보드 통합 Docker 이미지
├── docker-compose.yml          # 원클릭 실행용 Compose 설정
└── requirements.txt
```

---

## 2. Docker로 바로 실행하기 (권장)

Docker와 NVIDIA Container Toolkit이 설치된 환경에서 아래 명령어만으로 대시보드를 즉시 띄울 수 있습니다:

```bash
# 1. 이미지 빌드 및 대시보드 실행 (포트 8502)
docker compose up --build -d

# 브라우저 접속: http://localhost:8502
```

### Docker 컨테이너 내부에서 GPU 추론 직접 실행하기
```bash
# 1) Vanilla + LoRA MSA-Pairformer 단일/복합체 Fitness Score + Contact Map 추론
docker compose run --rm dashboard python dashboard/remote_infer.py \
  --msa_path dashboard/data/result/NIPAH_G_EFNB2/msa.a3m \
  --output_dir dashboard/remote_runs/test \
  --max_positions 10 \
  --use_lora

# 2) 다중 바이러스 일괄 평가 (Vanilla & LoRA)
docker compose run --rm dashboard python result/main.py
```

---

## 3. 로컬 Conda 환경에서 실행하기

```bash
conda activate pairformer

# 대시보드 실행 (시연용)
streamlit run dashboard/app_display.py --server.port 8502

# LoRA 파인튜닝 실행
python yoosun_nipah/train_lora_optimized.py

# AlphaFold-Multimer 예측 PDB vs 실제 구조 결합 계면(Contact Map) 비교
python for_share/compare_nipah_contacts.py <예측된_PDB_파일>
python for_share/compare_gp120_cd4.py <예측된_PDB_파일>
```

# 2VSM (Nipah Virus G - Human Ephrin-B2) MSA Pairformer 분석 과정

본 문서는 Nipah virus attachment glycoprotein G (NiV-G)와 호스트 수용체인 human Ephrin-B2 (EFNB2) 간의 복합체 구조 (PDB ID: 2VSM)를 바탕으로, **MSA-Pairformer** 모델을 활용해 접촉 지도 (Contact Map) 및 인터페이스 분석을 수행하는 전체 과정을 단계별로 설명합니다.

---

## 단계 1: 분석 대상 정의 및 체인 매핑
- **PDB ID:** `2VSM` (Nipah virus attachment glycoprotein in complex with human cell surface receptor ephrin-B2)
- **체인 정보:**
  - **호스트 수용체 (Human Ephrin-B2):** `B` 체인 (137 residues)
  - **병원체 단백질 (Nipah virus Glycoprotein G):** `A` 체인 (413 residues)
- **입력 형식:** `2VSM-B:A` (Format: `PDBID-HOST_CHAIN:PATHOGEN_CHAIN`)

---

## 단계 2: 실행 환경 구성
모든 분석 작업은 원격 서버 (`mooo4090`)의 전용 Conda 가상 환경에서 실행되었습니다.
- **Conda 가상 환경:** `pairformer`
- **실행 경로:** `/mnt/mooo/yoosun/army/viral-escape-plm/interactome`

---

## 단계 3: MSA (다중 서열 정렬) 추출 및 Stitching 메커니즘
서로 다른 종 (Host vs Virus) 간의 상호작용 분석을 위해 MSA를 생성하는 과정은 다음과 같습니다:

1. **구조 파일 다운로드:** PDB (`2VSM`) 구조 데이터를 RCSB PDB 서버에서 CIF 포맷으로 자동 다운로드합니다.
2. **서열 추출:** `utils.py`를 사용하여 `B` 체인 (Ephrin-B2)과 `A` 체인 (NiV-G)의 아미노산 서열을 추출합니다.
3. **ColabFold API 활용 (MMseqs2):** `msa_retrieval.py`는 ColabFold의 MMseqs2 API를 호출하여 각 서열의 상동 서열 (Homologs)을 검색합니다.
4. **Host-Pathogen 페어링 한계 극복 (Unpaired/Stitched MSA):**
   - 일반적인 박테리아나 단일 종 내의 단백질 복합체는 유전체 상의 인접도나 Taxonomy ID (TaxID) 일치 여부로 시퀀스를 1:1 페어링 (Paired MSA)할 수 있습니다.
   - 하지만 **호스트 (인간)와 패스젠 (바이러스)**은 유전체 구조와 종 정보가 완벽히 다르기 때문에 엄밀한 TaxID 기반 페어링이 불가능하여 페어링 깊이 (Depth)가 1이 됩니다. (실제 paired_msa.a3m 조회 시 1개의 쿼리 시퀀스만 매칭됨)
   - 이를 해결하기 위해 `pair_mode="unpaired_paired"` 모드를 사용합니다. 각 단백질에 대한 독립적인 MSA (unpaired MSA)를 먼저 생성한 뒤, 상대편 체인 영역을 갭 (`-`)으로 채워 스티칭 (Stitching)하여 통합된 서열 정렬 파일을 생성합니다.
   - MSA-Pairformer 모델은 이와 같이 결합된 형태의 MSA를 입력받아 어텐션 메커니즘을 통해 교차 체인 간의 상호작용 정보를 효과적으로 추론합니다.

---

## 단계 4: 분석 파이프라인 실행 명령어
실행한 MSA 추출 작업 명령어는 다음과 같습니다:
```bash
# conda 환경 활성화 및 분석 실행 (MSA 전용 추출 모드)
conda activate pairformer
cd /mnt/mooo/yoosun/army/viral-escape-plm/interactome
python run_analysis.py --pdb_id='2VSM-B:A' --msa_only=True
```

---

## 단계 5: 산출물 통계 및 경로 정보

### 1) MSA 추출 결과 요약
* **Paired MSA (호스트-패스젠 공동 정렬):** 1 sequence (쿼리 본인)
* **Host (Ephrin-B2) Unpaired MSA:** 3,357 sequences 검색됨
* **Pathogen (NiV-G) Unpaired MSA:** 58 sequences 검색됨
* **최종 결합 및 필터링 후 MSA 깊이 (max_msa_depth=512, greedy):** 512 sequences
  - **Host 전용 homologs:** 452 sequences
  - **Pathogen 전용 homologs:** 58 sequences
  - **Joint (Paired) homologs:** 2 sequences

### 2) 파일 위치 (Target Directory)
모든 최종 파일은 아래의 결과 디렉토리에 복사되었습니다:
- **경로:** `/mnt/mooo/yoosun/army/viral-escape-plm/yoosun_nipah/msa_pairformer_result/input/`
  - `final_msa.a3m`: 최종 스티칭된 MSA 파일 (MSA-Pairformer 입력용)
  - `msa_unpaired_paired_512_greedy.json`: MSA 깊이 통계 및 메타데이터 정보

---

## 단계 6: 향후 계획 (Next Steps)
- `yoosun_nipah/msa_pairformer_result/input/final_msa.a3m` 파일을 사용하여 MSA-Pairformer 모델의 추론 (Inference)을 구동합니다.
- 모델에서 예측된 접촉 지도 (Predicted Contact Map) 데이터를 `yoosun_nipah/msa_pairformer_result/result/`에 저장하고, 실제 PDB `2VSM` 구조에서 유도된 접촉 지도와의 정밀도 (Precision) 및 유사도를 시각화하여 분석할 예정입니다.

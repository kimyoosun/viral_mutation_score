# Host-Pathogen Docking Evaluation Tools

이 디렉토리는 예측된 단백질 복합체 구조(PDB 파일)와 실제 결정 구조(Ground Truth)를 비교하여 결합 인터페이스 접촉 지도(Contact Map) 및 예측 정확도(Interface Precision @ K)를 자동으로 분석해 주는 유틸리티 스크립트를 제공합니다.

## 1. HIV-1 gp120 - Human CD4 복합체 평가
* **실측 구조**: `1GC1.pdb` (gp120 - CD4 복합체)
* **실행 방법**:
  ```bash
  python compare_gp120_cd4.py <예측된_PDB_파일_경로>
  ```
  *(예시: `/home/mooolab/anaconda3/envs/pairformer/bin/python compare_gp120_cd4.py my_predicted_hiv_complex.pdb`)*
* **결과물**: 예측된 PDB 파일이 위치한 폴더 내에 `[파일명]_vs_real_contact.png` 비교 플롯 이미지 파일이 생성되고, 콘솔에 **Interface Precision @ K** 수치가 출력됩니다.

## 2. Nipah Virus G - Human Ephrin-B2 복합체 평가
* **실측 구조**: `2VSM.cif` (Nipah G - Ephrin-B2 복합체)
* **실행 방법**:
  ```bash
  python compare_nipah_contacts.py <예측된_PDB_파일_경로>
  ```
* **결과물**: 예측된 PDB 파일이 위치한 폴더 내에 `[파일명]_vs_real_contact.png` 비교 플롯 이미지 파일이 생성되고, 콘솔에 **Interface Precision @ K** 수치가 출력됩니다.

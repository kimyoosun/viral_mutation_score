# Structural Docking & Host-Pathogen Interaction Report

이 보고서는 ColabFold Multimer를 통한 단백질 복합체 구조 예측(Structural Docking) 및 접촉 지도(Contact Map) 비교 평가에서 매우 높은 정확도를 보여준 두 개의 주요 바이러스-호스트 수용체 복합체(**Nipah Virus G - Ephrin-B2** 및 **HIV-1 gp120 - CD4**)에 대한 생물학적 이론 배경 및 구조적 특징을 정리한 것입니다.

---

## 1. Nipah Virus G Glycoprotein - Human Ephrin-B2 복합체

### 1.1. 바이러스 및 질환 배경
* **바이러스명**: 니파 바이러스 (Nipah Virus, NiV)
* **분류**: *Paramyxoviridae*과, *Henipavirus*속 (BSL-4 위험군)
* **매개체 및 감염**: 과일박쥐(Pteropus)가 자연 저장소이며, 오염된 과일이나 돼지를 거쳐 인간에게 전파됩니다. 인간 감염 시 치명적인 급성 뇌염(Encephalitis) 및 호흡기 질환을 유발하며 치사율은 **40% ~ 75%**에 이릅니다.

### 1.2. 결합 파트너 정보 (Pathogen vs Host)
* **바이러스 당단백질 (Pathogen)**: **Glycoprotein G (NiV-G)**
  * 바이러스 외막에 존재하는 호스트 세포 부착 단백질입니다. 구조적으로는 C-말단에 $\beta$-propeller 도메인을 가진 Class II 막 단백질이며, 호스트 세포막의 Ephrin-B2에 강하게 결합하여 침투를 개시합니다.
* **호스트 세포 수용체 (Host)**: **Ephrin-B2 (EFNB2)**
  * 세포막 횡단 리간드로, 주로 혈관 내피세포(Endothelial cells) 및 뉴런(Neurons)에 높게 발현됩니다. 생체 내에서 Eph receptor 수용체 키나아제 계열과 상호작용하여 신경계 발달 및 혈관 신생을 조절하는 역할을 하지만, 니파 바이러스 감염 시에는 바이러스가 세포 내로 침투하는 열쇠(Primary Receptor)로 활용됩니다.

### 1.3. 구조적 상호작용 특징 및 PDB 기준
* **기준 PDB 구조**: **`2VSM`** (Nipah G - Human Ephrin-B2 복합체 결정 구조)
* **결합 인터페이스**: 
  * NiV-G의 $\beta$-propeller 상단 평면 중앙의 얕은 소수성 포켓에 Ephrin-B2의 GH loop 영역(특히 `Phe120` 잔기 등)이 쐐기처럼 박히는 구조적 상호작용을 보입니다.
  * 매우 보존되고 튼튼한 소수성 상호작용 및 수소결합 네트워크 덕분에 ColabFold를 통한 도킹 예측 성공률이 매우 높게 나타납니다.

---

## 2. HIV-1 gp120 - Human CD4 수용체 복합체

### 2.1. 바이러스 및 질환 배경
* **바이러스명**: 인간 면역결핍 바이러스 1형 (Human Immunodeficiency Virus type 1, HIV-1)
* **분류**: *Retroviridae*과, *Lentivirus*속
* **질환**: 보조 T 세포(Helper T cells)를 표적으로 감염·파괴하여 면역력을 극도로 파괴하는 후천성 면역결핍 증후군(AIDS)을 유발합니다.

### 2.2. 결합 파트너 정보 (Pathogen vs Host)
* **바이러스 외막 단백질 (Pathogen)**: **Envelope Glycoprotein gp120**
  * HIV-1 외막 스파이크는 gp120과 gp41의 삼량체(Trimer)로 구성됩니다. 이 중 gp120은 외부에 노출되어 호스트 세포의 CD4 수용체에 부착하는 역할을 담당합니다. CD4 결합 후 gp120의 구조 변화가 유도되어 보조 수용체(CCR5 또는 CXCR4)와의 결합 부위가 노출되고, 연쇄적으로 gp41이 작동하여 세포막 융합(Fusion)이 일어납니다.
* **호스트 세포 수용체 (Host)**: **CD4 Receptor**
  * 보조 T 세포(Helper T cells), 대식세포(Macrophages) 등의 표면에 발현되는 면역 세포 표면 단백질입니다. 면역 반응 중 주요조직적합성복합체 II형(MHC class II) 분자와 상호작용하는 물리적 공동 수용체 역할을 하지만, HIV-1의 첫 타겟이자 침투 통로로 오용됩니다. 4개의 세포외 도메인(D1-D4) 중 **D1 도메인**이 gp120 결합에 결정적입니다.

### 2.3. 구조적 상호작용 특징 및 PDB 기준
* **기준 PDB 구조**: **`1GC1`** (gp120 core - CD4 D1-D2 복합체 결정 구조)
* **결합 인터페이스**:
  * gp120 구조 내의 **CD4-binding loop** (365~371 영역) 및 **$\beta$-sandwich outer domain**, 그리고 가변 루프들을 포함하는 깊은 소수성 함몰 공간(CD4-binding pocket)에 CD4 D1 도메인의 `Phe43` 잔기가 핵심적인 소수성 상호작용을 통해 삽입됩니다.
  * 이 상호작용은 HIV-1 감염의 첫 번째 필수 단계로, 이번 구조 예측 평가에서 **81.18%의 고도로 매칭된 인터페이스 접촉 지도(Interface Precision @ K = 0.8118)**를 확보하는 데 성공했습니다.

---

## 3. 요약 비교 표

| 복합체 타겟 | 바이러스 종류 (Family) | 호스트 수용체 (Host Receptor) | 감염 유발 주요 표적 세포 | 대표 PDB 구조 | 결합 핵심 영역 특이사항 |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Nipah G - Ephrin-B2** | Paramyxoviridae | **Ephrin-B2 (EFNB2)** | 혈관 내피세포, 중추신경계 뉴런 | **2VSM** | Ephrin-B2의 GH Loop가 NiV-G 포켓에 삽입 |
| **HIV-1 gp120 - CD4** | Retroviridae | **CD4 Receptor** | 보조 T 세포 ($CD4^+$ T cells) | **1GC1** | CD4 D1 도메인의 Phe43 잔기가 gp120 포켓에 삽입 |

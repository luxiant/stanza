# 결정 원장 명세 (`docs/decisions/SPEC.md`)

이 문서는 Rust Stanza 프로젝트의 설계 결정 정본인 `docs/decisions/` 레지스터 5종의 JSON 스키마, 식별자 문법, `ENTRY_CARD` 병합 계약, `DD:` 표지 규약, 그리고 `cargo xtask check-ledger` 검증 계약을 규정합니다.

---

## 1. 레지스터 5종과 식별자 체계

설계 결정 원장은 `docs/decisions/` 디렉토리 아래에 위치한 JSON 파일 5종으로 구성됩니다. 코드에 직접 반영되는 설계 결정, 불변식, 조건부 이연, 기각안, 도메인 어휘만 원장에 수록하며, 아크 개막이나 페이즈 분할처럼 코드에 직접 반영되지 않는 절차·운영 사안은 원장에 등재하지 않습니다.

| 레지스터 이름 | 파일 경로 | 용도 | 식별자 정규 문법 | 예시 |
|---|---|---|---|---|
| `invariants` | `docs/decisions/invariants.json` | 프로젝트 불변식 | `^F-[0-9]+$` | `F-1` |
| `decisions` | `docs/decisions/decisions.json` | 확정된 설계 결정 | `^DQ-[0-9]+$` | `DQ-1` |
| `deferred` | `docs/decisions/deferred.json` | 조건부 이연 항목 | `^O-[0-9]+$` | `O-1` |
| `rejected` | `docs/decisions/rejected.json` | 기각된 설계안 | `^rej:[a-z0-9-]+$` | `rej:java-corenlp-bridge` |
| `glossary` | `docs/decisions/glossary.json` | 프로젝트 도메인 어휘 | `^term:[a-z0-9-]+$` | `term:mwt-span` |

- 모든 항목의 `id`는 소속 레지스터의 식별자 문법을 만족해야 합니다.
- 모든 `id`는 레지스터 5종 전체에 걸쳐 전역적으로 유일해야 합니다.

---

## 2. 최상위 JSON 구조 및 필드 스키마

### 2.1 최상위 래퍼

원장 레지스터 5종 파일은 모두 동일한 최상위 JSON 객체 구조를 따릅니다.

```json
{
  "schema_version": 1,
  "entries": []
}
```

- `schema_version`: 정수 `1`로 고정합니다. 스키마가 호환되지 않는 방식으로 변경될 때에만 버전을 올립니다.
- `entries`: 해당 레지스터의 항목 객체를 담는 JSON 배열입니다.

### 2.2 공통 필수 필드

레지스터 5종의 모든 항목 객체는 아래 다섯 가지 문자열 필드를 필수로 포함해야 하며, 어느 필드도 공백만으로 구성되거나 비어 있어서는 안 됩니다.

| 필드 | 타입 | 설명 |
|---|---|---|
| `id` | `string` | 레지스터별 문법을 따르는 전역 유일 식별자 |
| `title` | `string` | 항목의 핵심 내용을 요약한 제목 |
| `phase` | `string` | 항목이 최초 채택된 페이즈 식별자(예: `infra-1`) |
| `date` | `string` | 채택 날짜(`YYYY-MM-DD` 형식) |
| `summary` | `string` | 결정 또는 규범의 핵심 내용 요약 |

### 2.3 레지스터별 전용 필수 필드

1. **`invariants.json`**
   - `enforcement` (`string`, 비어 있지 않음): 불변식을 코드, 테스트, 리뷰, CI 수준에서 집행하는 수단
   - `status` (`string`, 비어 있지 않음): 불변식 상태(예: `"활성"`)
2. **`decisions.json`**
   - `rationale` (`string`, 비어 있지 않음): 결정을 채택한 설계 근거
   - `status` (`string`, 비어 있지 않음): 결정 상태(예: `"확정"`)
   - `references` (`string[]`): 이 결정이 근거로 삼거나 연결하는 다른 원장 항목의 `id` 배열이며, 배열에 기재된 모든 `id`는 원장 5종 어딘가에 실존해야 합니다.
3. **`deferred.json`**
   - `trigger` (`string`, 비어 있지 않음): 이연 항목을 발화시키거나 재검토할 조건
   - `status` (`string`): `"살아 있음"`, `"발화"`, `"닫힘"` 세 값 가운데 하나만 허용합니다.
   - `resolution` (`object | null`):
     - `status`가 `"살아 있음"` 또는 `"발화"`일 때는 반드시 `null`이어야 합니다.
     - `status`가 `"닫힘"`일 때는 반드시 `null`이 아닌 객체여야 하며, 그 안의 `reason` 문자열 필드는 `"소비"`, `"해소"`, `"철회"`, `"기각"` 네 값 가운데 하나여야 합니다.
     - 닫힌 이연 항목이라도 레지스터에서 행을 삭제하지 않고 `status`와 `resolution`을 갱신하여 참조 무결성을 유지합니다.
4. **`rejected.json`**
   - `rationale` (`string`, 비어 있지 않음): 해당 설계안을 기각한 근거
   - `alternative` (`string`, 비어 있지 않음): 기각한 대안 대신 채택한 접근 방식이나 후속 아크의 대체 계획
5. **`glossary.json`**
   - `definition` (`string`, 비어 있지 않음): 프로젝트 맥락에서의 정확한 용어 정의
   - `aliases` (`string[]`): 기존 Python Stanza나 관련 문헌에서 통용되는 동의어 및 별칭 목록

---

## 3. `ENTRY_CARD_<아크>_<n>.json` 병합 계약

페이즈에서 원장에 신규 항목을 추가하거나 기존 항목을 수정할 때는 리포지토리 루트에 배치된 `ENTRY_CARD_<아크>_<n>.json` 파일의 문면 전량을 정본으로 사용합니다.

- **최상위 키 구성**: `meta`(아크·페이즈·날짜·`schema_version`), 신규 항목을 레지스터별로 담는 `new`, 기존 항목 수정을 레지스터별로 담는 `amend`로 구성합니다.
- **적용 순서**: `new` 항목을 먼저 각 레지스터 파일에 반영한 뒤, `amend` 배열의 수정 지시를 순서대로 적용합니다.
- **`amend` 동사 3종**:
  - `append`: 대상 문자열 필드의 끝에 지정된 문면을 이어 붙입니다.
  - `set`: 대상 필드의 변경 후 전체 값을 지정합니다. 승인 결정 ID 배열(`authorizes`)을 필수로 포함해야 하며, 필드를 삭제하는 용도로는 사용하지 않습니다.
  - `remove`: 대상 필드에서 제거할 문자열 전문을 지정합니다. 대상 필드 안에서 정확히 한 번 일치해야 하며, 0회이거나 2회 이상 일치하면 임의로 선택하지 않고 병합 전체를 중단합니다. `authorizes` 배열을 필수로 포함해야 합니다.
- **원자성 및 문면 보존**: 항목 하나라도 스키마, 일치 조건, 참조 무결성에 어긋나면 건너뛰지 않고 병합 전체를 중단한 뒤 정지점 보고로 반송합니다. 집행 과정에서는 카드에 확정된 문면을 임의로 고치지 않습니다.
- **등가 검증 및 카드 삭제**: 병합을 마친 뒤에는 `ENTRY_CARD_*.json`의 모든 항목이 원장 5종에 문면 손실 없이 반영되었는지 등가 검증하고, `cargo xtask check-ledger` 통과를 확인한 뒤 루트의 `ENTRY_CARD_*.json` 파일을 삭제하여 동일 문면이 두 곳에 남지 않도록 관리합니다.

---

## 4. `DD:` 결정 표지 및 이연 ID 교차 검증 계약

### 4.1 `DD:` 결정 표지 규약

- 원장의 설계 결정을 구현하거나 결정이 설계 근거가 되는 Rust 소스 코드 자리에는 `// DD:<ID> — <one-line English summary>` 형식의 한 줄 영어 주석을 부착합니다.
- 한 줄에 표지 하나를 원칙으로 하며, 여러 결정이 함께 적용되면 `// DD:` 주석을 줄마다 나누어 적습니다.
- 표지가 붙은 코드를 다른 모듈이나 위치로 이동할 때는 표지도 함께 이동합니다.
- 사용자나 외부 호출자에게 노출될 수 있는 `#[error("...")]` 속성 문자열과 `Display` 구현 문자열 내부에는 `DD:` 표지를 절대로 포함하지 않습니다.

### 4.2 미구현 경로의 이연 ID 인용 규약

- 프로덕션 코드의 미구현 경로는 패닉(`todo!`, `unimplemented!`, `panic!`)이나 무음 성공을 반환하지 않고, 반드시 `StanzaError::unimplemented(deferred_id, feature)` 또는 `StanzaError::Unimplemented { deferred_id, feature }`를 반환합니다.
- 인용된 `deferred_id`는 `O-<n>` 형식이어야 하며, `docs/decisions/deferred.json`에 `"살아 있음"` 또는 `"발화"` 상태로 실존해야 합니다. `"닫힘"` 상태이거나 원장에 존재하지 않는 이연 ID를 인용하면 검증이 실패합니다.

---

## 5. `cargo xtask check-ledger` 및 `cargo xtask ci` 검증 계약

순수 Rust 도구 `xtask`는 아래 검증 항목을 자동으로 집행합니다.

1. **원장 5종 스키마 및 무결성 검증**: `schema_version == 1`, 공통·전용 필수 필드 비공란 여부, 레지스터별 ID 문법, 5종 전역 ID 유일성, `decisions[].references` 대상 실존 여부, `deferred[].status`와 `resolution`의 일치 여부를 검사합니다.
2. **`DD:` 표지 교차 검증**: 워크스페이스 전체 `.rs` 파일(`target/` 제외)에서 `// DD:<ID>` 주석의 모든 `<ID>`가 원장 5종에 실존하는지 검사하고, `#[error(...)]` 속성 및 `Display` 구현 문자열 내부에 `DD:` 표지가 포함되면 실패 처리합니다.
3. **이연 ID 교차 검증**: 프로덕션 `.rs` 파일(`src/**/*.rs`, `crates/*/src/**/*.rs`, `#[cfg(test)]` 모듈 본문 및 `tests/` 제외)에서 `StanzaError::Unimplemented` 또는 `StanzaError::unimplemented(` 호출에 인용된 `O-<n>` 식별자가 `deferred.json`에 활성(`"살아 있음"` 또는 `"발화"`) 상태로 실존하는지 검사합니다.
4. **프로덕션 금지 패턴 및 `unsafe` 정적 스캔**: 프로덕션 `.rs` 파일에서 `.unwrap()`, `panic!(`, `todo!(`, `unimplemented!(`, `.unwrap_or_default()`, `let _ = `, 직전 비공백 줄에 `// INVARIANT:` 주석이 없는 `.expect(`, `#[allow(deprecated)]`(공백 및 복합 인자 변형 포함), `#![feature(`, 그리고 `#[allow(unsafe_code)]`, `unsafe {`, `unsafe fn` 출현 및 직전 줄 `// SAFETY:` 누락을 탐지하여 위반 시 실패 처리합니다.
5. **표준 5단계 CI (`cargo xtask ci`)**: `check-ledger`, `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, `cargo doc --workspace --no-deps`(`RUSTDOCFLAGS="-D warnings"`)를 순서대로 실행하고, 어느 한 단계라도 실패하면 즉시 비정상 종료 코드를 반환합니다.

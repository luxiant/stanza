# Rust Stanza 아키텍처 설계서 (`docs/architecture.md`)

이 문서는 Stanford NLP Group의 Python 자연어 처리 라이브러리 `stanza`(`v1.15.1` 기준선)를 순수 Rust로 재구현하는 워크스페이스의 계층 구조, 모듈 경계, 에러 격리 계약, 그리고 결정 원장 거버넌스를 정의합니다.

---

## 1. 프로젝트 목표 및 아키텍처 불변식

본 프로젝트는 기존 Python Stanza 사용자의 코드 관례를 최대한 이어받으면서, 원본 코드베이스에 누적되어 있던 순환 결합과 외부 런타임 종속성을 구조적으로 해소하는 것을 목표로 삼습니다. 모든 설계와 구현은 결정 원장(`docs/decisions/invariants.json`)에 등록된 세 가지 프로젝트 불변식을 준수해야 합니다.

| 불변식 ID | 제목 | 핵심 계약 |
|---|---|---|
| `F-1` | 표면 API 연속성 및 동작 동등성 불변식 | 최상위 `stanza` 크레이트에서 `Pipeline`, `MultilingualPipeline`, `Document`, `Sentence`, `Token`, `Word`, `Span`, `DownloadMethod`, `download` 등 기존 표면 API와 CoNLL-U 기반 데이터 형식을 우선적으로 유지하며 `v1.15.1` 기준선과 동작 동등성을 추구합니다. |
| `F-2` | 시점 중립적 코드 작성 불변식 | 워크스페이스 전역에서 `edition = "2024"`와 `stable` 도구 체인을 유지하고, 표준 라이브러리(`std`)를 우선 사용하며, nightly 기능, `deprecated`·`future-incompatible` API, 외부 크레이트의 실험적 피처를 금지합니다. 외부 크레이트의 타입과 에러를 공개 시그니처에서 격리하며, `#[non_exhaustive]`·옵션 구조체 기반 비파괴적 API 진화와 개방형 중립 포맷을 우선 채택합니다. |
| `F-3` | 단방향 계층 및 비순환 파이프라인 불변식 | 모든 내부 크레이트는 상위 계층에서 하위 계층으로만 의존하는 비순환 방향 그래프(DAG)를 유지하며, 계층 간 상호 참조와 교차 결합을 구조적으로 차단합니다. |

### 기존 Python Stanza의 5대 결합 지점 해소 전략

1. **구문 분석(`constituency`)과 서버·Protobuf 간 교차 결합**: 기존에는 구문 분석 모델과 평가 코드가 Java CoreNLP 서버 및 Protobuf 메시지에 결합되어 있었습니다. 본 프로젝트에서는 구문 분석 모델과 평가 로직을 순수 Rust 데이터 모델(`stanza-doc`) 및 모델 계층(`stanza-models`)에 분리 배치하고, CoreNLP·Protobuf 브릿지는 전면 기각합니다(`rej:java-corenlp-bridge`).
2. **`Semgrex`와 코어(`conll`/`doc`) 간 순환 결합**: 기존에는 패턴 쿼리 엔진과 코어 문서·CoNLL 모듈이 서로를 참조했습니다. 본 프로젝트에서는 2계층 `stanza-doc`이 순수 문서·트리·CoNLL-U 코덱만 소유하고, 7계층 `stanza-query`가 `stanza-doc`을 단방향으로만 참조하도록 경계를 고정합니다.
3. **Java CoreNLP 런타임 종속성**: 기존 `install_corenlp`, `download_corenlp_models`, `CoreNLPClient` 경로가 요구하던 JVM 런타임과 GPL-3.0 라이선스 충돌 위험을 제거하고, `Semgrex`, `Ssurgeon`, `Tsurgeon`, `TokensRegex`, UD Enhancer를 순수 Rust로 재구현합니다(`rej:java-corenlp-bridge`).
4. **리소스(`stanza.resources`)와 파이프라인(`stanza.pipeline`) 간 상수 상호 참조**: 기존에는 `stanza.resources.common`이 `stanza.pipeline._constants`를 가져오고 파이프라인이 다시 리소스 유틸리티를 참조하는 상호 결합이 존재했습니다. 본 프로젝트에서는 표준 프로세서 상수와 `ProcessorName` 열거형, 버전 상수, 언어 코드 정규화를 1계층 `stanza-infra`로 분리하여 양쪽 상위 계층이 모두 1계층만 단방향으로 참조하도록 정렬합니다(`DQ-13`).
5. **학습-추론 단절 및 Python Pickle 의존**: 기존 체크포인트(`.pt`) 로드 경로가 임의 코드 실행 위험을 수반하는 Python Pickle 바이트코드 해석에 의존했습니다. 본 프로젝트에서는 Pickle 실행 경로를 전면 기각하고(`rej:pickle-execution`), 후속 `nn` 및 `training` 아크에서 ZIP 텐서 스토리지 메타데이터만 안전하게 파싱하는 제한적 리더와 `safetensors` 변환 경로를 통해 학습과 추론이 동일한 텐서 포맷을 공유하도록 설계합니다.

---

## 2. 단방향 8계층 워크스페이스 설계

워크스페이스는 최상위 라이브러리 파사드(`stanza`) 아래 1계층부터 8계층까지의 내부 라이브러리 크레이트와 별도 진입점 크레이트(`stanza-cli`, `xtask`)로 구성됩니다. 상위 계층 크레이트는 자신보다 낮은 계층 번호의 크레이트만 의존할 수 있으며, 동일 계층이나 상위 계층으로의 역방향 의존성은 허용되지 않습니다.

```text
                        +-----------------------------+
                        |   stanza (최상위 파사드)     |
                        +--------------+--------------+
                                       | (각 아크 완료 시 순차 재노출)
          +----------------------------+----------------------------+
          v                                                         v
[CLI] stanza-cli                                       [거버넌스] xtask (독립 도구)
          |
          v
[8계층] stanza-training  (모델 학습 루프, 데이터셋 준비, 체크포인트 저장)
          |
          v
[7계층] stanza-query     (순수 Rust Semgrex, Ssurgeon, Tsurgeon, TokensRegex, UD Enhancer)
          |
          v
[6계층] stanza-models    (Tokenizer, MWT, POS, Lemma, Depparse, NER, Sentiment, Constituency, Coref, MorphSeg)
          |
          v
[5계층] stanza-nn        (순수 Rust 텐서 백엔드, 레이어, 안전한 가중치 로더, 임베딩/CharLM)
          |
          v
[4계층] stanza-pipeline  (Processor 트레이트, ProcessorRegistry, Pipeline, MultilingualPipeline)
          |
          v
[3계층] stanza-resources (resources_<ver>.json 매니페스트, DownloadMethod, 모델 다운로더, 언어 별칭)
          |
          v
[2계층] stanza-doc       (Document, Sentence, Token, Word, Span, Tree, CorefChain, Vocab, CoNLL-U 코덱)
          |
          v
[1계층] stanza-infra     (StanzaError, 버전·프로세서 상수, 기본 경로 해석, 결정론적 JSON/TOML, 진단 파사드)
```

| 계층 | 크레이트 이름 | 담당 아크 | 상태 (`doc-1` 기준) | 주요 책임 |
|---|---|---|---|---|
| 최상위 파사드 | `stanza` (루트 `.`) | 전 아크 | 구축 완료 (1·2계층 1차 재노출) | 사용자 단일 진입점(`prelude` 없이 루트 직접 재노출) |
| 1계층 | `crates/stanza-infra` | `infra` | 구축 완료 (`infra-1`, `doc-1` 에러 확장) | 통합 에러(`E001`~`E099`, `E101`~`E102`), 상수, 기본 경로 해석, 직렬화 보조, 진단 |
| 2계층 | `crates/stanza-doc` | `doc` | 1차 구축 완료 (`doc-1`; `doc-2` 예정) | UD 핵심 문서 모델, 개체명·상호참조 모델, `to_dict`/`from_dict`, CoNLL-U 왕복 코덱 (`doc-2`에서 `tree`, `vocab`, `validate` 증설) |
| 3계층 | `crates/stanza-resources` | `resources` | 예정 | 매니페스트 파싱, 언어 별칭 사전, 모델 다운로드 및 캐시 검증 |
| 4계층 | `crates/stanza-pipeline` | `pipeline` | 예정 | `Processor` 트레이트, 레지스트리, 단일·다국어 파이프라인 |
| 5계층 | `crates/stanza-nn` | `nn` | 예정 | 텐서 연산, 신경망 레이어, 안전한 체크포인트·`safetensors` 로더 |
| 6계층 | `crates/stanza-models` | `models` | 예정 | 11종 표준 프로세서 추론 모델 구현 |
| 7계층 | `crates/stanza-query` | `query` | 예정 | 순수 Rust 패턴 매칭·변환 엔진 및 UD Enhancer |
| 8계층 | `crates/stanza-training` | `training` | 예정 | 학습 파이프라인, 데이터셋 전처리 경로(`default_paths.py` 위임분) |
| CLI | `crates/stanza-cli` | `cli` | 예정 | 명령줄 인터페이스 바이너리 |
| 거버넌스 | `xtask` | `infra` | 구축 완료 (`infra-1`) | 원장·`DD:`·금지 패턴·`unsafe` 검증 및 5단계 CI 실행기 |

### 영구 기각 항목 (원장 `rejected.json`)

- **`rej:java-corenlp-bridge`**: 로컬 JVM 기동·설치 헬퍼(`install_corenlp`, `download_corenlp_models`)와 원격 HTTP·Protobuf 브릿지(`CoreNLPClient`, `CoreNLP_pb2`)는 구현하지 않으며, 필요한 언어 분석 기능은 `stanza-query`에서 순수 Rust로 직접 대체합니다.
- **`rej:pickle-execution`**: PyTorch `.pt` 파일 로드 시 Python Pickle 바이트코드를 실행하거나 임의 객체를 복원하는 경로는 구현하지 않으며, 안전한 ZIP 텐서 메타데이터 리더 또는 `safetensors` 변환 도구를 통해 사전학습 모델과 호환성을 확보합니다.

---

## 3. 현재 구축된 크레이트 및 모듈 경계 (`doc-1` 기준)

`infra-1`과 `doc-1` 페이즈를 거쳐 4종 멤버 워크스페이스(`stanza`, `crates/stanza-infra`, `crates/stanza-doc`, `xtask`)와 1·2계층 라이브러리, 최상위 파사드 2계층 1차 재노출, 그리고 강화된 거버넌스 도구 `xtask`를 구축했습니다.

### 3.1 최상위 파사드 크레이트: `stanza` (`src/lib.rs`)

- `DQ-5`, `DQ-29`, `DQ-32`에 따라 `stanza::prelude` 모듈을 신설하지 않고 루트 네임스페이스에서 공개 기호를 직접 재노출합니다.
- `doc-1` 기준 공개 재노출 기호:
  - 1계층 에러·상수·경로·직렬화·진단: `StanzaError`, `Result`, `constants`, `CRATE_VERSION`, `STANZA_BASELINE_VERSION`, `RESOURCES_VERSION`, `ProcessorName`, `normalize_lang_code`, `paths`, `ENV_RESOURCES_DIR`, `resolve_resources_dir`, `default_resources_dir`, `serde`, `diag`
  - 2계층 문서·코덱 (`doc-1` 1차 개통, 타입 15종·모듈 2종): `doc`, `conll`, `Document`, `Sentence`, `Token`, `Word`, `Span`, `CorefChain`, `CorefMention`, `CorefAttachment`, `CorefWordIndex`, `TokenId`, `WordId`, `Dependency`, `CoNLL`, `ConllReadOptions`, `ConllWriteOptions`
- 아직 구현되지 않은 `doc-2` 기호(`Tree`, `Vocab`, CoNLL-U 구조 검증기)와 상위 계층 기호(`Pipeline`, `download` 등)는 미구현 스텁으로 선노출하지 않고 각 담당 페이즈·아크에서 순차적으로 개통합니다.

### 3.2 1계층 라이브러리: `crates/stanza-infra`

승인된 외부 의존성 6종(`thiserror`, `serde`, `serde_json`, `toml`, `directories`, `tracing`)만 루트 `[workspace.dependencies]`로부터 상속받으며, 다음 다섯 개 모듈로 책임을 분리합니다.

| 모듈 | 주요 공개 인터페이스 | 책임 및 확정 기준 |
|---|---|---|
| `error` | `StanzaError`, `Result<T>`, 편의 생성자 8종, `StanzaError::code` | 전 계층 공용 `#[non_exhaustive]` 에러 타입과 코드(`E001`~`E005`, `E099`, `E101`~`E102`) 제공 |
| `constants` | `CRATE_VERSION`, `STANZA_BASELINE_VERSION` (`"1.15.1"`), `RESOURCES_VERSION` (`"1.15.0"`), 프로세서 문자열 상수 11종, `ProcessorName`, `normalize_lang_code` | 원본 `v1.15.1` 실측과 일치하는 버전 및 표준 프로세서 11종(`langid`, `tokenize`, `mwt`, `pos`, `lemma`, `depparse`, `ner`, `sentiment`, `constituency`, `coref`, `morphseg`) 정의 |
| `paths` | `ENV_RESOURCES_DIR` (`"STANZA_RESOURCES_DIR"`), `resolve_resources_dir`, `default_resources_dir` | 환경 조회 클로저와 플랫폼 캐시 디렉토리(`default_cache_dir`)를 주입받는 순수 함수와 `directories::BaseDirs::cache_dir()` 연결 편의 함수를 분리합니다. 미설정 시 비-Windows에서는 `<cache_dir>/stanza/1.15.0/resources`, Windows에서는 `<cache_dir>/StanfordNLP/stanza/Cache/1.15.0/resources`를 반환하며, `STANZA_RESOURCES_DIR`이 빈 문자열이거나 공백만 포함하면 `StanzaError::Environment`(`E004`)를 반환합니다. |
| `serde` | `from_json_str`, `to_json_string_pretty`, `read_json`, `write_json_pretty`, `from_toml_str`, `read_toml` | `BTreeMap` 기반 결정론적 직렬화를 지원하며 `serde_json` 및 `toml` 에러를 `StanzaError::Serialization`(`E002`), 파일 I/O 에러를 `StanzaError::Io`(`E001`)로 격리합니다. |
| `diag` | `warn_with_code`, `info_with_code`, `debug_with_code` | 전역 `tracing` 구독자를 초기화하거나 변경하지 않고 도메인 코드가 포함된 구조화 진단 이벤트를 발행합니다. |

- `STANZA_RESOURCES_URL`, `STANZA_RESOURCES_VERSION`, `STANZA_MODEL_URL`, `PRETRAIN_NAMES`는 `resources` 아크로, `stanza/utils/default_paths.py`의 학습·데이터셋 경로 24종은 `training` 아크로 위임하여 1계층 비대화를 방지합니다.

### 3.3 2계층 라이브러리: `crates/stanza-doc`

`crates/stanza-doc`은 내부 크레이트 가운데 1계층 `stanza-infra`와 승인 외부 크레이트 `serde` 두 종에만 단방향으로 의존합니다(`DQ-19`, `DQ-21`). 신규 외부 의존성 없이 표준 라이브러리(`std`)만을 기반으로 구축했으며, 모든 공개 핵심 타입은 `Rc`나 `RefCell` 없이 `Send + Sync` 값 의미론을 만족합니다.

- **계층 단일 소유 모델 (`DQ-22`, `DQ-24`, `DQ-32`)**: `Document`가 `Vec<Sentence>`를, `Sentence`가 `Vec<Token>`과 별도 Enhanced UD 빈 노드 목록(`empty_words: Vec<Word>`)을, `Token`이 하위 `Vec<Word>`를 직접 소유합니다. 부모 역참조(`_sent`, `_doc`, `_parent`)를 전면 배제하고 비공개 필드와 공개 생성자·접근자·수정자 중심으로 설계하여 `doc-2`의 `Sentence.constituency` 확장을 비파괴적으로 대비합니다. `to_dict`와 CoNLL-U 직렬화에서는 `0.k` 빈 노드를 문장 선두에, `i.k` 빈 노드를 `word.id == i` 직후(MWT 범위 내부 포함)에 정확히 인터리빙합니다(`DQ-32`).
- **모듈 경계 (`doc`, `conll`)**:

| 모듈 | 주요 공개 인터페이스 | 책임 및 확정 계약 |
|---|---|---|
| `doc` | `Document`, `Sentence`, `Token`, `Word`, `Span`, `Dependency<'a>`, `TokenId`, `WordId`, `CorefChain`, `CorefMention`, `CorefAttachment`, `CorefWordIndex`, `TokenDict`, `WordDict`, `SpanDict`, `SentenceDict`, `DocumentDict`, `split_comment`, `misc_*` | 1-indexed 일반 ID·MWT 범위(`1 <= start < end`)·Empty Node 소수 ID(`minor >= 1`) 검증, `Sentence::empty_words` 별도 소유 및 `all_words()` 오름차순 병합, `Sentence` 주석 단일 정본 동기화(`sent_id`, `doc_id`, `speaker`, `sentiment`), `Span` 인덱스 범위 참조(`Range<usize>`)와 `span_tokens`/`span_words`, `Dependency<'a>` 루트 안전 표현(`governor == None`, `governor_id() == 0`, `governor_text() == "ROOT"`), 순수 `format_*` 및 `print_*`, BIOES·BIO `build_ents`(비정상 태그 `E101`), 강타입 `to_dict`/`from_dict` 및 결정론적 JSON 왕복 제공(`DQ-22`~`DQ-28`, `DQ-32`) |
| `conll` | `CoNLL`, `ConllReadOptions`, `ConllWriteOptions`, `CONLL_FIELD_COUNT` | 8종 진입점(`conll2doc`, `conll2doc_file`, `doc2conll`, `doc2conll_text`, `write_doc2conll`, `conll2dict`, `dict2conll`, `dict2conll_text`)과 `*_with_options` 제공. 기본값은 무손실 왕복(`ignore_gapping = false`, 주석 원문 순서 보존, `head == None` 시 `_`, `FORM == "_"`일 때만 리터럴 `_` `FORM`/`LEMMA` 보존, `misc` 원문 순서 유지, LF/CRLF 입력 정규화 및 결정론적 LF·끝 `\n\n` 출력)이며, 형식·ID·HEAD·MWT 범위 위반 시 1-indexed 행·열을 담은 `StanzaError::Conll`(`E102`)을 반환(`DQ-30`~`DQ-32`) |

### 3.4 거버넌스 및 CI 도구: `xtask`

- `DQ-9`에 따라 외부 의존성을 `serde`와 `serde_json` 두 종으로만 제한하고, 순수 Rust 렉서(`xtask/src/lexer.rs`)와 정적 스캐너(`xtask/src/scanner.rs`)를 통해 원장·소스 무결성을 검증합니다.
- `doc-1`에서 `DQ-18`에 따라 프로덕션 정적 스캔에 `#[allow(deprecated)]`(공백·복합 인자·내부 속성 변형 포함)와 `#![feature(` 탐지를 편입했습니다.
- `.cargo/config.toml`의 `xtask` 별칭을 통해 `cargo xtask check-ledger`와 `cargo xtask ci` 명령을 제공합니다.

---

## 4. 에러 처리 및 의존성 격리 계약

### 4.1 `StanzaError` 변형 및 분류 코드 체계

`StanzaError`는 `#[non_exhaustive]`로 선언되어 후속 아크에서 `Document`, `Resources`, `Pipeline`, `Model` 같은 상위 도메인 변형을 비파괴적으로 추가할 수 있습니다.

| 변형 | 코드 | 의미 및 사용 경계 | `Error::source()` |
|---|---|---|---|
| `StanzaError::Io` | `E001` | 파일시스템 및 스트림 입출력 실패 | `Some(&std::io::Error)` |
| `StanzaError::Serialization` | `E002` | JSON, TOML 등 구조화 포맷 직렬화·역직렬화 실패 | `None` (외부 에러 격리) |
| `StanzaError::InvalidInput` | `E003` | 미지 프로세서명, 빈 언어 코드, 제어 문자 등 호출자 입력 위반 | `None` |
| `StanzaError::Environment` | `E004` | 공백·빈 `STANZA_RESOURCES_DIR` 또는 플랫폼 캐시 디렉토리 미탐지 | `None` |
| `StanzaError::Config` | `E005` | 설정 조합 및 구성 검증 실패 | `None` |
| `StanzaError::Unimplemented` | `E099` | 결정 원장 이연 항목(`O-<n>`)에 연결된 미구현 경로 | `None` |
| `StanzaError::Document` | `E101` | 2계층 문서 모델 불변식 위반, 잘못된 ID·참조·NER 태그 형식 오류 | `None` |
| `StanzaError::Conll` | `E102` | 2계층 CoNLL-U 파싱·직렬화 형식 오류(1-indexed `line`, `column` 위치 포함) | `None` |

- **계층별 에러 코드 대역 (`DQ-20`)**: `E001`~`E099`(`infra`), `E100`~`E199`(`doc`), `E200`~`E299`(`resources`), `E300`~`E399`(`pipeline`), `E400`~`E499`(`nn`·`models`), `E500`~`E599`(`query`·`training`). `doc-2`의 CoNLL-U 구조 검증기가 산출하는 다중 진단 리포트는 `stanza-doc` 전용 구조체로 유지하여 1계층 역류를 차단합니다.

### 4.2 `F-2`·`DQ-18` 시점 중립성 및 외부 의존성 격리 원칙

- 공개 함수와 메서드의 반환 타입은 항상 `stanza_infra::Result<T>`를 사용하며, `serde_json::Value`, `serde_json::Error`, `toml::de::Error` 같은 외부 크레이트의 구체 타입과 에러를 공개 시그니처나 `StanzaError` 공개 필드에 직접 노출하지 않습니다(`DQ-11`, `DQ-21`).
- 표준 라이브러리 타입인 `std::io::Error`만 `StanzaError::Io`의 `#[source]` 필드로 예외 허용합니다.
- 모든 외부 의존성은 워크스페이스 루트 `Cargo.toml`의 `[workspace.dependencies]` 한 곳에서만 선언하며, `[workspace.lints.rust]`에서 `unsafe_code = "deny"`, `missing_docs = "warn"`, `deprecated = "deny"`, `future_incompatible = { level = "deny", priority = -1 }`을 워크스페이스 전역에 상속합니다(`DQ-3`, `DQ-4`, `DQ-18`).
- 표준 라이브러리(`std`)로 해결할 수 있는 기능은 신규 외부 크레이트 없이 직접 구현하며, 확장 가능한 공개 열거형과 옵션 구조체(`ConllReadOptions`, `ConllWriteOptions` 등)에는 `#[non_exhaustive]`를 기본 적용합니다(`DQ-18`).

### 4.3 `DQ-12` 미구현 경로의 이연 ID 인용 규약

- 프로덕션 코드에서는 `todo!()`, `unimplemented!()`, `panic!()`을 호출하거나 무음 성공을 반환하지 않습니다.
- 의도적으로 후속 아크로 넘긴 미구현 경로는 반드시 `StanzaError::unimplemented("O-<n>", "<feature>")`를 반환해야 하며, 인용한 `O-<n>` 식별자는 `docs/decisions/deferred.json`에 `"살아 있음"` 또는 `"발화"` 상태로 실존해야 합니다.

---

## 5. 결정 원장 및 품질 게이트 거버넌스

### 5.1 결정 원장 5종과 `DD:` 추적 체계

- 설계 결정의 정본은 `docs/decisions/` 아래 5개 JSON 레지스터(`invariants.json`, `decisions.json`, `deferred.json`, `rejected.json`, `glossary.json`)가 보관하며, 스키마와 `ENTRY_CARD` 병합 절차는 `docs/decisions/SPEC.md`에 명문화되어 있습니다(`DQ-6`).
- 원장 결정을 구현하거나 근거로 삼는 Rust 코드 위치에는 `// DD:<ID> — <one-line English summary>` 영어 주석을 부착하여 코드와 원장 사이의 추적성을 유지합니다.
- 사용자나 외부 호출자에게 노출되는 `#[error("...")]` 속성 문면과 `Display` 구현 문자열에는 `DD:` 표지를 절대 포함하지 않으며, 이를 위반하면 `cargo xtask check-ledger`가 즉시 실패 처리합니다(`DQ-7`).

### 5.2 `cargo xtask ci` 5단계 자동 검증 구조

정지점 보고와 커밋 전에는 단일 표준 명령인 `cargo xtask ci`를 실행하여 아래 5단계를 순서대로 통과해야 합니다(`DQ-8`, `DQ-9`).

1. **`cargo xtask check-ledger`**:
   - 원장 5종 스키마(`schema_version == 1`), ID 문법, 전역 유일성, `decisions[].references` 참조 무결성, `deferred` 상태·`resolution` 정합성 검사
   - 워크스페이스 전체 `.rs` 파일의 `// DD:<ID>` 실존 대조 및 `#[error(...)]`/`Display` 내 `DD:` 유출 차단
   - 프로덕션 `.rs` 파일(`src/**`, `crates/*/src/**`, `#[cfg(test)]` 및 `tests/` 제외)의 `StanzaError::Unimplemented` 이연 ID 활성 상태 검증
   - 프로덕션 `.rs` 파일의 금지 패턴(`.unwrap()`, `panic!`, `todo!`, `unimplemented!`, `.unwrap_or_default()`, `let _ = `, 직전 줄 `// INVARIANT:` 없는 `.expect(`, `#[allow(deprecated)]`, `#![feature(`) 및 `unsafe` 출현(`#[allow(unsafe_code)]`, `unsafe {`, `unsafe fn`, `// SAFETY:` 누락) 정적 스캔
2. **`cargo fmt --all -- --check`**: 워크스페이스 전역 코드 서식 일관성 확인
3. **`cargo clippy --workspace --all-targets -- -D warnings`**: 모든 타겟(라이브러리, 바이너리, 단위·통합 테스트)의 경고 0건 확인
4. **`cargo test --workspace`**: 워크스페이스 전체 단위·통합·문서 테스트 통과 확인
5. **`RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`**: 공개 API 영어 Rustdoc 누락 및 내부 링크 깨짐 0건 확인

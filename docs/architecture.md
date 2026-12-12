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
5. **학습-추론 단절 및 Python Pickle 의존**: 기존 체크포인트(`.pt`) 로드 경로가 임의 코드 실행 위험을 수반하는 Python Pickle 바이트코드 해석에 의존했습니다. 본 프로젝트에서는 Pickle 실행 경로를 전면 기각하고(`rej:pickle-execution`), 5계층 `stanza-nn`의 안전 가중치 로더(`weights`)에서 정본 `safetensors` 단일 파일·번들 디렉토리 포맷과 비실행 화이트리스트 기반 PyTorch `.pt` ZIP 및 레거시 비-ZIP 순차 컨테이너 리더·변환 경로를 제공하여 학습과 추론이 동일한 텐서 포맷을 공유하도록 정렬했습니다(`DQ-107`~`DQ-109`, `DQ-118`).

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

| 계층 | 크레이트 이름 | 담당 아크 | 상태 (`query-1` 기준) | 주요 책임 |
|---|---|---|---|---|
| 최상위 파사드 | `stanza` (루트 `.`) | 전 아크 | 구축 완료 (1~6계층 완결, 7계층 1차 개통) | 사용자 단일 진입점(`prelude` 없이 루트 직접 재노출, `cuda`/`metal` 선택 피처 5·6계층 전달) |
| 1계층 | `crates/stanza-infra` | `infra` | 구축 완료 (`infra-1`, `doc-1`~`query-1` 에러 확장, 동결) | 통합 에러(`E001`~`E099`, `E101`~`E104`, `E201`~`E205`, `E301`~`E303`, `E401`~`E406`, `E501`~`E502`), 상수, 기본 경로 해석, 직렬화 보조, 진단 |
| 2계층 | `crates/stanza-doc` | `doc` | 구축 완료 (`doc-1`·`doc-2` 완결, 동결) | UD 핵심 문서 모델, 개체명·상호참조 모델, `to_dict`/`from_dict`, CoNLL-U 코덱, 구문 트리(`Tree`)·PTB 코덱, 어휘 사전 계층(`Vocab`·`MultiVocab`), CoNLL-U Level 1·2 구조 검증기 |
| 3계층 | `crates/stanza-resources` | `resources` | 구축 완료 (`resources-1`·`resources-2` 9대 모듈 완결, 동결) | `DownloadMethod` 정본, 호스팅·환경 설정(`ResourceConfig`), 전체 언어 카탈로그(`LanguageCatalog`), 강타입 매니페스트(`ResourceManifest`), 로컬 캐시·인벤토리(`ResourceCache`), 순수 해석 엔진(`DownloadPlan`·`ResolvedPipelineResources`), 순수 Rust MD5 검증(`checksum`), 2단계 안전 ZIP 추출(`archive`), 동기 HTTP 전송 어댑터(`transport`), 원자적 다운로더·4계층 리소스 준비기(`download`) |
| 4계층 | `crates/stanza-pipeline` | `pipeline` | 구축 완료 (`pipeline-1`·`pipeline-2` 8대 모듈 완결, 동결) | 강타입 설정(`config`), 백엔드 중립 컨텍스트(`context`), 객체 안전·`Send + Sync` 실행 계약(`processor`), 요구사항 검증·정렬 엔진(`requirements`), 명시적 레지스트리(`registry`), 비신경망 내장 프로세서 2종(`builtin`), 단일 언어 오케스트레이터(`core`), 다국어 라우터 및 `std` 기반 LRU 캐시(`multilingual`) |
| 5계층 | `crates/stanza-nn` | `nn` | 구축 완료 (`nn-1`·`nn-2` 16대 모듈 완결, 동결) | `Candle` 주력 어댑터 기반 장치·텐서·자동미분(`device`, `tensor`), 파라미터 저장소(`params`), `safetensors`·PyTorch ZIP·레거시 순차 `.pt` 안전 로더(`weights`), 기초 레이어·드롭아웃·1D CNN(`layers`), 옵티마이저 6종·클리핑·스케줄러(`optim`), 순환 블록(`rnn`), 구조 예측·생성·MST(`biaffine`, `crf`, `seq2seq`, `mst`), 공유 표현·싱글플라이트 캐시(`pretrain`, `charlm`, `cache`), 내장 `TransformerEncoder`·`ContextualEmbedder`·PEFT/LoRA(`transformer`), 오프라인 골든 텐서 패리티 하네스(`parity`) |
| 6계층 | `crates/stanza-models` | `models` | 구축 완료 (`models-1`~`models-3` 15대 모듈 완결, 동결) | 4·5계층 및 HF/LoRA 격리 브릿지(`bridge`), 공통 어휘·번들·배칭(`common`), 순수 Rust `HfSubwordTokenizer`(`subword`), 핵심 UD 5종(`tokenize`, `mwt`, `pos`, `lemma`[`lemma::contextual` 포함], `depparse`), 응용 4종(`ner`, `sentiment`[`ModelType::Constituency` 개통], `langid`, `morphseg`), 구조·문서 2종(`constituency`[`TreeEmbedding` 포함], `coref`), 표준 11종 일괄 레지스트리(`registry`) |
| 7계층 | `crates/stanza-query` | `query` | 1차 구축 완료 (`query-1` 5대 모듈; `query-2` 2대 모듈 예정) | 순수 Rust 패턴 매칭·그래프 재작성 엔진(`matcher`, `attr`, `tokensregex`, `semgrex`, `ssurgeon`) 및 예정된 `tsurgeon`·UD `enhancer` |
| 8계층 | `crates/stanza-training` | `training` | 예정 | 학습 파이프라인, 데이터셋 전처리 경로(`default_paths.py` 위임분), `Evalb` 및 혼동 행렬 평가 유틸(`confusion.py` 이관분) |
| CLI | `crates/stanza-cli` | `cli` | 예정 | 명령줄 인터페이스 바이너리 |
| 거버넌스 | `xtask` | `infra` | 구축 완료 (`infra-1`) | 원장·`DD:`·금지 패턴·`unsafe` 검증 및 5단계 CI 실행기 |

### 영구 기각 항목 (원장 `rejected.json`, 총 4종)

- **`rej:java-corenlp-bridge`**: 로컬 JVM 기동·설치 헬퍼(`install_corenlp`, `download_corenlp_models`)와 원격 HTTP·Protobuf 브릿지(`CoreNLPClient`, `CoreNLP_pb2`)는 구현하지 않으며, 필요한 언어 분석 기능은 `stanza-query`에서 순수 Rust로 직접 대체합니다.
- **`rej:pickle-execution`**: PyTorch `.pt` 파일 로드 시 Python Pickle 바이트코드를 실행하거나 임의 객체를 복원하는 경로는 구현하지 않으며, 안전한 ZIP 텐서 메타데이터 리더 또는 `safetensors` 변환 도구를 통해 사전학습 모델과 호환성을 확보합니다.
- **`rej:libtorch-ffi`**: `tch-rs`나 C++ `libtorch` FFI 바인딩에 의존하는 방안은 순수 Rust 재작성 목표, 배포 단순성, 그리고 `#![deny(unsafe_code)]` 규율과 충돌하기 때문에 영구 기각합니다.
- **`rej:onnx-primary-backend`**: ONNX Runtime(`ort`)을 주력 5계층 백엔드로 채택하는 방안은 추론 전용 구조로 인해 8계층 `stanza-training` 학습·역전파를 통합 지원할 수 없으므로 영구 기각합니다.

---

## 3. 현재 구축된 크레이트 및 모듈 경계 (`query-1` 기준)

`infra-1`부터 `models-3`까지의 1~6계층 공식 동결 기준선 위에 `query-1` 페이즈를 완료하여 9종 멤버 워크스페이스(`stanza`, `crates/stanza-infra`, `crates/stanza-doc`, `crates/stanza-resources`, `crates/stanza-pipeline`, `crates/stanza-nn`, `crates/stanza-models`, `crates/stanza-query`, `xtask`)와 7계층 `crates/stanza-query` 1차 5대 모듈(`matcher`, `attr`, `tokensregex`, `semgrex`, `ssurgeon`), 최상위 파사드의 7계층 1차 개통, 그리고 거버넌스 도구 `xtask`를 구축했습니다. 승인 외부 크레이트는 `query-1`에서 `DQ-18` 4대 채택 기준에 따라 순수 Rust 선형 시간 정규식 크레이트 `regex = "1"`(`default-features = false`, 최소 피처 `["std", "perf", "unicode-case", "unicode-perl", "unicode-gencat", "unicode-bool", "unicode-script"]`) 1종을 신규 편입하여 총 12종(`thiserror`, `serde`, `serde_json`, `toml`, `directories`, `tracing`, `ureq`, `zip`, `candle-core`, `candle-nn`, `safetensors`, `regex`) 체제로 확장했으며, `regex::Regex`와 `regex::Error`는 `crates/stanza-query/src/matcher.rs` 내부로 완전히 격리했습니다(`DQ-170`, `DQ-172`).

### 3.1 최상위 파사드 크레이트: `stanza` (`src/lib.rs`)

- `DQ-5`, `DQ-29`, `DQ-32`, `DQ-43`, `DQ-58`, `DQ-72`, `DQ-86`, `DQ-97`, `DQ-115`, `DQ-132`, `DQ-145`, `DQ-157`, `DQ-167`, `DQ-183`에 따라 `stanza::prelude` 모듈을 신설하지 않고 루트 네임스페이스에서 공개 기호를 직접 재노출하며, 기본 CPU 경로(`default = []`)와 선택 가속 피처(`cuda = ["stanza-nn/cuda", "stanza-models/cuda"]`, `metal = ["stanza-nn/metal", "stanza-models/metal"]`)를 전달합니다. 순수 CPU 크레이트인 `stanza-query`는 가속 피처에 편입하지 않습니다.
- `query-1` 기준 공개 재노출 기호:
  - 1계층 에러·상수·경로·직렬화·진단: `StanzaError`, `Result`, `constants`, `CRATE_VERSION`, `STANZA_BASELINE_VERSION`, `RESOURCES_VERSION`, `ProcessorName`, `normalize_lang_code`, `paths`, `ENV_RESOURCES_DIR`, `resolve_resources_dir`, `default_resources_dir`, `serde`, `diag`
  - 2계층 문서·코덱·구문 트리·어휘 사전·구조 검증기 (`doc-1`·`doc-2` 완결 개통, 모듈 5종 및 타입·함수 31종): `doc`, `conll`, `tree`, `vocab`, `validate`, `Document`, `Sentence`, `Token`, `Word`, `Span`, `CorefChain`, `CorefMention`, `CorefAttachment`, `CorefWordIndex`, `TokenId`, `WordId`, `Dependency`, `CoNLL`, `ConllReadOptions`, `ConllWriteOptions`, `Tree`, `Vocab`, `CharVocab`, `CompositeVocab`, `MultiVocab`, `VocabEntry`, `ValidationLevel`, `ValidationOptions`, `ValidationIssue`, `ValidationReport`, `validate_conllu_str`, `validate_conllu_str_with_options`, `validate_conllu_file`, `validate_conllu_file_with_options`, `validate_document`, `validate_sentence`
  - 3계층 리소스 관리·원격 전송·다운로더 (`resources-1`·`resources-2` 완결 개통, 모듈 1종 및 핵심 타입·함수 19종): `resources` (`pub use stanza_resources as resources`), `DownloadMethod`, `ResourceConfig`, `ResourceManifest`, `ResourceCache`, `InstalledInventory`, `ResourceRequest`, `PackageSpec`, `ProcessorSpec`, `DownloadPlan`, `ResolvedPipelineResources`, `download`, `download_with_options`, `prepare_pipeline_resources`, `DownloadOptions`, `DownloadReport`, `ProxyConfig`, `TransportConfig`, `ExtractOptions`, `ExtractReport`
  - 4계층 파이프라인 핵심 실행 계약 및 단일·다국어 오케스트레이터 (`pipeline-1`·`pipeline-2` 완결 개통, 모듈 1종 및 핵심 기호 19종): `pipeline` (`pub use stanza_pipeline as pipeline`), `Processor`, `ProcessorFactory`, `ProcessorContext`, `DeviceSpec`, `ProcessorConfig`, `ConfigValue`, `Requirement`, `ProcessorSpecEntry`, `ExecutionPlan`, `ProcessorRegistry`, `Pipeline`, `PipelineOptions`, `PipelineInput`, `PipelineStream`, `DEFAULT_STREAM_BATCH_SIZE`, `MultilingualPipeline`, `MultilingualPipelineOptions`, `LanguageDetector`, `DEFAULT_MULTILINGUAL_CACHE_SIZE`
  - 5계층 신경망 공통 엔진 (`nn-1`·`nn-2` 완결 개통, 모듈 1종 [`stanza::nn` 16대 모듈 전체] 및 루트 대표 기호 총 13종): `nn` (`pub use stanza_nn as nn`), `ComputeDevice`, `DeviceRequest`, `DType`, `Tensor`, `ParamStore`, `Checkpoint`, `CheckpointFormat`, `CheckpointLoadOptions`, `FoundationCache`, `Pretrain`, `CharLm`, `ContextualEmbedder`, `LoraAdapter`
  - 6계층 신경망 모델 및 표준 11종 프로세서 (`models-1`~`models-3` 최종 완결 개통, 모듈 1종 [`stanza::models` 15대 모듈 전체] 및 루트 대표 기호 총 29종): `models` (`pub use stanza_models as models`), `default_registry`, `register_models`, `default_pipeline_options`, `default_multilingual_options`, `TokenizerModel`, `MwtModel`, `PosModel`, `LemmaModel`, `DepparseModel`, `TokenizeProcessor`, `MwtProcessor`, `PosProcessor`, `LemmaProcessor`, `DepparseProcessor`, `HfSubwordTokenizer`, `LemmaClassifierModel`, `NerModel`, `SentimentModel`, `LangIdModel`, `MorphSegModel`, `NerProcessor`, `SentimentProcessor`, `LangIdProcessor`, `MorphSegProcessor`, `ConstituencyModel`, `ConstituencyProcessor`, `TreeEmbedding`, `CorefModel`, `CorefProcessor`
  - 7계층 순수 Rust 패턴 쿼리 및 그래프 재작성 엔진 (`query-1` 1차 개통, 모듈 1종 [`stanza::query` 5대 모듈 `attr`, `matcher`, `tokensregex`, `semgrex`, `ssurgeon`] 및 루트 대표 기호 총 14종): `query` (`pub use stanza_query as query`), `TokensRegexPattern`, `TokensRegexMatcher`, `TokensRegexOptions`, `TokensRegexDocResult`, `GraphViewMode`, `SemgrexPattern`, `SemgrexMatcher`, `SemgrexOptions`, `SemgrexDocResult`, `SsurgeonPattern`, `SsurgeonRuleSet`, `SsurgeonRuleSpec`, `SsurgeonOptions`, `SsurgeonDocResult`
- 기존 1~6계층 재노출을 그대로 보존하며, 미구현된 `query-2` 기호(`tsurgeon`, `enhancer`)와 8계층(`stanza-training`) 기호는 미구현 스텁으로 선노출하지 않고 후속 페이즈와 아크에서 순차 개통합니다.

### 3.2 1계층 라이브러리: `crates/stanza-infra`

승인된 외부 의존성 6종(`thiserror`, `serde`, `serde_json`, `toml`, `directories`, `tracing`)만 루트 `[workspace.dependencies]`로부터 상속받으며, 다음 다섯 개 모듈로 책임을 분리합니다.

| 모듈 | 주요 공개 인터페이스 | 책임 및 확정 기준 |
|---|---|---|
| `error` | `StanzaError`, `Result<T>`, 편의 생성자 26종, `StanzaError::code` | 전 계층 공용 `#[non_exhaustive]` 에러 타입과 코드(`E001`~`E005`, `E099`, `E101`~`E104`, `E201`~`E205`, `E301`~`E303`, `E401`~`E406`, `E501`~`E502`) 제공 |
| `constants` | `CRATE_VERSION`, `STANZA_BASELINE_VERSION` (`"1.15.1"`), `RESOURCES_VERSION` (`"1.15.0"`), 프로세서 문자열 상수 11종, `ProcessorName`, `normalize_lang_code` | 원본 `v1.15.1` 실측과 일치하는 버전 및 표준 프로세서 11종(`langid`, `tokenize`, `mwt`, `pos`, `lemma`, `depparse`, `ner`, `sentiment`, `constituency`, `coref`, `morphseg`) 정의 |
| `paths` | `ENV_RESOURCES_DIR` (`"STANZA_RESOURCES_DIR"`), `resolve_resources_dir`, `default_resources_dir` | 환경 조회 클로저와 플랫폼 캐시 디렉토리(`default_cache_dir`)를 주입받는 순수 함수와 `directories::BaseDirs::cache_dir()` 연결 편의 함수를 분리합니다. 미설정 시 비-Windows에서는 `<cache_dir>/stanza/1.15.0/resources`, Windows에서는 `<cache_dir>/StanfordNLP/stanza/Cache/1.15.0/resources`를 반환하며, `STANZA_RESOURCES_DIR`이 빈 문자열이거나 공백만 포함하면 `StanzaError::Environment`(`E004`)를 반환합니다. |
| `serde` | `from_json_str`, `to_json_string_pretty`, `read_json`, `write_json_pretty`, `from_toml_str`, `read_toml` | `BTreeMap` 기반 결정론적 직렬화를 지원하며 `serde_json` 및 `toml` 에러를 `StanzaError::Serialization`(`E002`), 파일 I/O 에러를 `StanzaError::Io`(`E001`)로 격리합니다. |
| `diag` | `warn_with_code`, `info_with_code`, `debug_with_code` | 전역 `tracing` 구독자를 초기화하거나 변경하지 않고 도메인 코드가 포함된 구조화 진단 이벤트를 발행합니다. |

- `STANZA_RESOURCES_URL`, `STANZA_RESOURCES_VERSION`, `STANZA_MODEL_URL`, `PRETRAIN_NAMES`는 3계층 `crates/stanza-resources::config`에 배치했고, `stanza/utils/default_paths.py`의 학습·데이터셋 경로 24종은 `training` 아크로 위임하여 1계층 비대화를 방지합니다.

### 3.3 2계층 라이브러리: `crates/stanza-doc`

`crates/stanza-doc`은 내부 크레이트 가운데 1계층 `stanza-infra`와 승인 외부 크레이트 `serde` 두 종에만 단방향으로 의존합니다(`DQ-19`, `DQ-21`, `DQ-42`). `doc-1`과 `doc-2` 전 구간에서 신규 외부 의존성을 0종으로 유지하며 표준 라이브러리(`std`)만을 기반으로 5대 모듈(`doc`, `conll`, `tree`, `vocab`, `validate`)을 완결했고, 모든 공개 핵심 타입은 `Rc`나 `RefCell` 없이 `Send + Sync` 값 의미론을 만족합니다.

- **계층 단일 소유 모델 (`DQ-22`, `DQ-24`, `DQ-32`, `DQ-35`, `DQ-44`)**: `Document`가 `Vec<Sentence>`를, `Sentence`가 `Vec<Token>`·별도 Enhanced UD 빈 노드 목록(`empty_words: Vec<Word>`)·선택적 구문 트리(`constituency: Option<Tree>`)를, `Token`이 하위 `Vec<Word>`를 직접 소유합니다. 부모 역참조(`_sent`, `_doc`, `_parent`)를 전면 배제하고 비공개 필드와 공개 생성자·접근자·수정자 중심으로 설계했습니다. `Sentence.constituency`는 `# constituency = <PTB>` 주석(`*NL*` 개행 이스케이프 포함, 공란·다중 트리 `E103` 거부)과 양방향 단일 정본으로 동기화되며, `to_dict`와 CoNLL-U 직렬화에서는 `0.k` 빈 노드를 문장 선두에, `i.k` 빈 노드를 `word.id == i` 직후(MWT 범위 내부 포함)에 정확히 인터리빙합니다.
- **5대 완결 모듈 경계 (`doc`, `conll`, `tree`, `vocab`, `validate`)**:

| 모듈 | 주요 공개 인터페이스 | 책임 및 확정 계약 |
|---|---|---|
| `doc` | `Document`, `Sentence`, `Token`, `Word`, `Span`, `Dependency<'a>`, `TokenId`, `WordId`, `CorefChain`, `CorefMention`, `CorefAttachment`, `CorefWordIndex`, `TokenDict`, `WordDict`, `SpanDict`, `SentenceDict`, `DocumentDict`, `split_comment`, `misc_*` | 1-indexed 일반 ID·MWT 범위(`1 <= start < end`)·Empty Node 소수 ID(`minor >= 1`) 검증, `Sentence::empty_words` 별도 소유 및 `all_words()` 오름차순 병합, `Sentence` 주석 단일 정본 동기화(`sent_id`, `doc_id`, `speaker`, `sentiment`, `constituency`), `Span` 인덱스 범위 참조(`Range<usize>`)와 `span_tokens`/`span_words`, `Dependency<'a>` 루트 안전 표현, 순수 `format_*` 및 `print_*`, BIOES·BIO `build_ents`(비정상 태그 `E101`), 강타입 `to_dict`/`from_dict` 및 결정론적 JSON 왕복 제공(`DQ-22`~`DQ-28`, `DQ-32`, `DQ-35`) |
| `conll` | `CoNLL`, `ConllReadOptions`, `ConllWriteOptions`, `CONLL_FIELD_COUNT` | 8종 진입점(`conll2doc`, `conll2doc_file`, `doc2conll`, `doc2conll_text`, `write_doc2conll`, `conll2dict`, `dict2conll`, `dict2conll_text`)과 `*_with_options` 제공. 기본값은 무손실 왕복(`ignore_gapping = false`, 주석 원문 순서 보존, `head == None` 시 `_`, `FORM == "_"`일 때만 리터럴 `_` `FORM`/`LEMMA` 보존, `misc` 원문 순서 유지, LF/CRLF 입력 정규화 및 결정론적 LF·끝 `\n\n` 출력)이며, 형식·ID·HEAD·MWT 범위 위반 시 `StanzaError::Conll`(`E102`), 손상된 `# constituency` 주석 시 `StanzaError::Tree`(`E103`) 반환(`DQ-30`~`DQ-32`, `DQ-35`) |
| `tree` | `Tree` | 단일 소유 `Send + Sync` 구문 트리(`label`, `children`)와 표준 라이브러리 기반 PTB S-expression 양방향 코덱(`from_ptb_str`, `parse_ptb_list`, `to_ptb_string`, `pretty_print` [후행 개행 없음], `Display`, `FromStr`), 최상위 이중 괄호 `((S ...))` 암묵적 `ROOT` 래핑(빈 괄호 `()` 및 내부 무레이블 노드 `E103` 거부), 리프 전용 `-LRB-`/`-RRB-` 언이스케이프, `all_leaves_are_preterminals`·`simplify_labels`·`prune_none -> Option<Tree>`·`reverse`·`remap_*`·`replace_words`·`replace_tags`·`count_unary_depth` 제공(`DQ-33`, `DQ-34`, `DQ-44`). 전이·이진화는 `stanza-models`로, `Tsurgeon`은 `stanza-query`로, `Evalb` 및 코퍼스 통계 정적 메서드는 `stanza-training`으로 위임 |
| `vocab` | `Vocab`, `CharVocab`, `CompositeVocab`, `VocabEntry`, `MultiVocab`, `PAD`/`UNK`/`EMPTY`/`ROOT` 및 ID 상수(`0`~`3`), `VOCAB_PREFIX`, `VOCAB_SCHEMA_VERSION` | `BTreeMap`·`Vec<String>` 기반 결정론적 사전(빈도 내림차순·동률 사전 오름차순), 조합 기반 `CharVocab`, `keyed`(`BTreeMap`) 및 `positional`(`Vec<Vocab>`으로 10개 초과 슬롯 숫자 순서 보존, `get_positional_vocab`·`lens` 제공) `CompositeVocab`, `#[non_exhaustive]` `VocabEntry`, `MultiVocab`, 그리고 명시적 `schema_version`·`kind` 태그를 갖춘 결정론적 JSON 직렬화·역직렬화 무결성 검증(`E104`) 제공(`DQ-36`~`DQ-38`, `DQ-44`) |
| `validate` | `ValidationLevel`, `ValidationOptions`, `ValidationIssue`, `ValidationReport`, `UD_UPOS_TAGS`, `UD_UNIVERSAL_DEPRELS`, `validate_conllu_str`, `validate_conllu_str_with_options`, `validate_conllu_file`, `validate_conllu_file_with_options`, `validate_document`, `validate_sentence` | 표준 라이브러리 기반 순수 Rust CoNLL-U 구조 검증기. `udtools` 공식 kebab-case `testid` 체계를 따르며 언어 독립적 Level 1(10열·공백·`invalid-utf` U+FFFD·문장 경계·ID 시퀀스·단일 단어 구간 `b==e` 포함 MWT·Empty Node·`HEAD` 정수 문법)과 Level 2(단일 루트·비순환 트리·17개 UPOS·계층/다중값/대소문자 무시 정렬 `FEATS`·37개 보편 주 `DEPREL` 및 `root` 일치·Enhanced `DEPS` 및 `ref`·연결성)를 다중 진단 리포트로 보고하며, `ValidationOptions` 기본값(`max_level = Level2`, `allow_empty_document = false`, `check_enhanced_deps = true`, `require_sent_id = false`, `require_text_comment = false`, `require_unix_newlines = false`)을 제공(`DQ-39`, `DQ-40`, `DQ-44`). 언어별 외부 메타데이터 규칙(Level 3~5)은 `O-1`로 이연 |

- **상위 계층 이관 및 이연 경계**:
  - `stanza/utils/confusion.py`는 원본 실측 결과 추론·문서 코어 경로 의존이 0건인 순수 평가·학습 도구로 확인되어 2계층에 배치하지 않고 8계층 `stanza-training`으로 이관합니다(`DQ-41`).
  - 언어별 외부 UD 메타데이터(`deprels.json`, `feats.json`, `edeprels.json`, `tospace.json`)에 의존하는 CoNLL-U Level 3~5 언어 종속 검증은 원장 이연 항목 `O-1`로 추적하며, 향후 `resources` 또는 `training` 아크에서 메타데이터 공급 경로가 확정될 때 `ValidationLevel`을 비파괴적으로 확장합니다.

### 3.4 3계층 라이브러리: `crates/stanza-resources`

`crates/stanza-resources`는 내부 크레이트 가운데 오직 1계층 `stanza-infra`에만 단방향으로 의존하며(2계층 `stanza-doc` 및 4계층 파이프라인 미의존 유지), 승인 외부 크레이트 가운데 `serde`, `ureq` (`default-features = false, features = ["rustls", "socks-proxy"]`, `tokio`·`openssl-sys` 비유입), `zip` (`default-features = false, features = ["deflate"]`) 3종을 연결하여 9대 모듈(`config`, `lang`, `manifest`, `cache`, `resolver`, `checksum`, `archive`, `transport`, `download`) 구조를 완결했습니다(`DQ-45`, `DQ-47`, `DQ-60`, `DQ-61`, `DQ-63`). 모든 외부 크레이트 구체 타입과 에러는 `transport.rs`와 `archive.rs` 내부 어댑터 뒤로 완전히 격리했으며, 모든 공개 타입과 `ResourceTransport` 트레이트 경계가 `Send + Sync`를 만족합니다.

| 모듈 | 주요 공개 인터페이스 | 책임 및 확정 계약 |
|---|---|---|
| `config` | `DownloadMethod`, `ResourceConfig`, `ENV_RESOURCES_URL`, `ENV_RESOURCES_VERSION`, `ENV_MODEL_URL`, `PRETRAIN_NAMES`, `DEFAULT_RESOURCES_URL`, `STANFORDNLP_RESOURCES_URL`, `STANZA_RESOURCES_GITHUB`, `DEFAULT_MODEL_URL` | 3계층 정본 `#[non_exhaustive]` `DownloadMethod`(`Default = DownloadResources`, 소문자 `Display`, 공백 트림·대소문자 무시 `FromStr`, `as_code`/`from_code` `1`~`3`, `snake_case` 직렬화)와 환경 주입 순수 해석(`resolve_with_env`, 빈·공백 환경 변수 `E004`), `resolve_resources_json_url`(`stanford`/`stanfordnlp` 별칭·`resources_branch`), `expand_model_url` 제공(`DQ-49`, `DQ-50`, `DQ-59`) |
| `lang` | `LanguageCatalog`, `MULTILINGUAL_LANG_CODE`, `lcode2lang`, `lang2lcode`, `lookup_lang_name`, `lookup_lang_code`, `canonicalize_lang`, `canonicalize_lang_with_aliases`, `resolve_lang_code`, `known_lang_codes`, `is_right_to_left` | 원본 `v1.15.1` `models/common/constant.py` 전량 테이블(`lcode2lang` 519건, `lang2lcode` 565건, `langlower2lcode` 562건, `RIGHT_TO_LEFT` 31건)과 `resources_1.15.0.json` 정준 별칭(`no -> nb`, `zh -> zh-hans`, `multilingual`) 기반 결정론적 카탈로그 제공. 공백→`_` 보조 치환과 하이픈 보존, 동적 별칭 우선·순환 차단(`E202`) 및 엄격 조회(`E201`) 지원(`DQ-51`, `DQ-59`) |
| `manifest` | `ResourceManifest`, `LanguageManifestEntry`, `LanguageResources`, `PackageProcessors`, `ModelEntry`, `ModelDependency` | 순수 `serde` 커스텀 `Visitor`/`SerializeMap`으로 `resources_1.15.0.json` 실측 스키마(`packages` 및 `optional`, `default_processors`, `default_md5`·`alternate_default_md5`, `ModelEntry.alternate_md5`·`dependencies`)를 강타입 모델링하고 차기 스키마(`1.16.0` 보조 메타 필드)와 전방 호환 유지. 적재 무결성(`E202`), 동적 별칭 우선 `resolve_lang`(`E201`), `validate`(`lemma == "identity"` 예외 허용, 별칭·의존성 순환 차단) 제공(`DQ-52`, `DQ-53`, `DQ-59`) |
| `cache` | `ResourceCache`, `InstalledInventory`, `InstalledLanguage`, `InstalledModel`, `RESOURCES_MANIFEST_FILENAME`, `DEFAULT_ZIP_FILENAME`, `MODEL_FILE_EXTENSION` | `<model_dir>/<lang>/<processor>/<package>.pt` 및 `default.zip` 경로 조립과 경로 탈출 차단(`E201`), 부재 디렉토리 빈 인벤토리 반환, `.pt` 없는 프로세서 디렉토리(`package: None`, 재귀 바이트 합계) 보고, `resources.json`→정적 카탈로그→코드 순 `lang_name` 보강, 원본 `list_installed.py` 5열 정렬 테이블(`format_installed`, 후행 개행 없음) 제공(`DQ-54`, `DQ-59`) |
| `resolver` | `ResourceRequest`, `PackageSpec`, `ProcessorSpec`, `DownloadPlan`, `DownloadItem`, `ResolvedPipelineResources`, `ResolvedProcessor`, `ResolvedModel`, `DEFAULT_EXTERNAL_VARIANTS`, `IDENTITY_LEMMA_PACKAGE`, `resolve_pipeline_resources`, `build_download_plan` | 3단계 `add_mwt`, `optional` 명시 활성화, `ProcessorName::ALL`→`PRETRAIN_NAMES`→사전순 정렬, 다중 패키지(`ner`), 재귀 의존성 전개 및 순환 차단(`E202`), 비다운로드 기본 테이블(`lemma == "identity"`, `tokenize` 4종 `jieba`·`spacy`·`sudachipy`·`pythainlp`; CoreNLP `depparse/converter` 배제 + `with_external_variants` 주입), 미존재 프로세서·패키지 엄격 `E201` 반환, `DownloadPlan`(`expected_md5`, `alternate_md5`, `is_archive`)과 4계층 연계 계약 `ResolvedPipelineResources`(`ensure_all_present`) 분리 제공(`DQ-55`~`DQ-57`, `DQ-59`) |
| `checksum` | `Md5Hasher`, `HashingWriter<W>`, `md5_bytes`, `md5_file`, `normalize_md5_hex`, `verify_md5`, `MD5_DIGEST_LEN`, `MD5_HEX_LEN`, `STREAM_BUFFER_SIZE` | `#![deny(unsafe_code)]` 아래 표준 라이브러리(`std`)만으로 구현한 순수 Rust RFC 1321 스트리밍 MD5 해셔(암호학적 보안 목적이 아닌 Stanza 매니페스트 무결성 대조 전용). 단일 패스 `HashingWriter`, 128 KiB 스트리밍 `md5_file`, 주 `md5` 및 롤링 폴백 `alternate_md5` 대조(불일치 `E204`, 32자리 hex 위반 `E202`) 제공(`DQ-61`, `DQ-67`) |
| `archive` | `ExtractOptions`, `ExtractReport`, `extract_zip_safely`, `DEFAULT_MAX_ENTRIES`, `DEFAULT_MAX_ENTRY_BYTES`, `DEFAULT_MAX_TOTAL_BYTES` | `zip`(`deflate` 최소 피처) 내부 격리 및 2단계 안전 추출 제공. 1단계 쓰기 전 전수 검사에서 `name_raw()`·`name()` 원문 검사(`..` 세그먼트, `\`, 선행 `/`, 드라이브 접두어, 널 문자 차단) + `enclosed_name()` + `is_symlink()`/`unix_mode()` 특수 파일 차단 + 개수·선언 크기 상한 검증을 수행하고, 2단계에서 `Read::take(max_entry_bytes + 1)` 실제 바이트 계측과 임시 파일 원자적 교체로 Zip Slip과 Zip Bomb을 이중 방어(위반 `E205`, OS I/O `E001`) (`DQ-61`, `DQ-69`) |
| `transport` | `ResourceTransport`, `TransferRequest`, `TransferResponse`, `ProxyConfig`, `TransportConfig`, `HttpTransport`, `HfResolveTarget`, `parse_hf_resolve_url`, `is_retryable_network_error` | 동기 `Send + Sync` 전송 추상 경계와 `ureq`(`rustls` + `socks-proxy`, 비동기 런타임·OpenSSL 미사용) 어댑터 제공. 128 KiB 스트리밍 복사, `Content-Length` 절단 감지(`E203`), 기본 타임아웃(연결 30초·읽기 120초)·`max_redirects` 10·`max_retries` 2, 스킴별(`http`/`https`/`all`)·`no_proxy` 직접 해석, 표준 라이브러리 기반 HF Hub URL 판별, `HF_TOKEN`/`HUGGING_FACE_HUB_TOKEN` 환경 클로저 해석(빈 명시 토큰 `E005`, `Debug` 마스킹), `huggingface.co` HTTPS 한정 토큰 부착 및 `RedirectAuthHeaders::SameHost` 크로스도메인 유출 차단 제공(`DQ-60`, `DQ-64`~`DQ-66`) |
| `download` | `DownloadOptions`, `DownloadReport`, `DownloadedArtifact`, `fetch_or_load_manifest`, `download`, `download_with_options`, `download_with_transport`, `prepare_pipeline_resources`, `prepare_pipeline_resources_with_transport` | 동일 파일 시스템 고유 임시 파일(PID + `AtomicU64`)과 `Drop` 정리 가드, `flush`·`sync_data`·MD5/매니페스트 검증 후 원자적 교체, 일시적 오류(408/429/500/502/503/504·타임아웃) 임시 파일 단위 재시도(404 등 확정 4xx 즉시 `E203`) 구현. `DownloadOptions::new`는 `allow_pretrain = true`, `prefer_default_zip = true`로 `default.zip` 해제 후 원본 아카이브를 보존하며, `ReuseResources`에서 아카이브·모델이 모두 유효하면 다운로드와 재추출을 생략. 4계층 전용 `prepare_pipeline_resources`는 `prefer_default_zip = false`, `allow_pretrain = false`로 개별 `.pt`와 보조 의존성을 준비하고 `DownloadMethod::None` 시 네트워크 없이 MD5(`E204`)·`ensure_all_present`(`E201`)만 수행(`DQ-68`, `DQ-70`, `DQ-71`) |

- **배제·비발화·분리 경계 (`DQ-48`)**: `installation.py`(Java CoreNLP 설치 헬퍼)는 `rej:java-corenlp-bridge`에 따라 영구 배제하며, `../stanza-original/stanza-resources/` 실물에 UD 검증 규칙 파일이 0건임을 확인하여 `O-1`을 비발화 상태로 유지하고, 릴리스 매니페스트 생성 스크립트 `prepare_resources.py`는 8계층 `stanza-training`·릴리스 도구 영역으로 분리합니다.

### 3.5 4계층 라이브러리: `crates/stanza-pipeline` (`pipeline-1`·`pipeline-2` 8대 모듈 완결)

`crates/stanza-pipeline`은 내부 크레이트 가운데 1~3계층(`stanza-infra`, `stanza-doc`, `stanza-resources`)과 승인 외부 크레이트 `serde` 4종에만 단방향으로 의존하며 `pipeline-1`과 `pipeline-2` 전 구간에서 신규 외부 크레이트를 0종으로 유지합니다(`DQ-74`, `DQ-76`, `DQ-88`). 병렬 배치 실행(`std::thread::scope`)과 다국어 LRU 캐시(`Mutex`, `BTreeMap`, `VecDeque`, `Arc`)를 모두 표준 라이브러리만으로 구현했고, 공개 시그니처와 구조체 필드에서 `serde_json::Value` 같은 외부 구체 타입을 전면 배제하며 핵심 공개 타입과 동적 트레이트 객체 전체가 `Send + Sync`를 만족합니다.

| 모듈 | 주요 공개 인터페이스 | 책임 및 확정 계약 |
|---|---|---|
| `config` | `ConfigValue`, `ProcessorConfig`, `split_processor_options`, `standard_processor_names` | 외부 구체 타입을 배제한 자체 `#[non_exhaustive]` 설정 값과 비공개 필드 기반 강타입 설정 구조체 제공. 미존재 키 `Ok(None)`·타입 불일치 및 음수 `usize` `E005` 반환, 3계층 `ResolvedProcessor` 변환(`from_resolved`, `identity`/단일 외부 변형 자동 설정 및 동일 카테고리 다중 의존 `"<category>/<package>"` 키 규칙), 최장 `<processor>_` 접두사 매칭 기반 순수 `<processor>_<option>` 분배 제공(`DQ-80`, `DQ-81`, `DQ-87`) |
| `context` | `DeviceSpec`, `ProcessorContext` | 백엔드 중립 `#[non_exhaustive]` 실행 장치(`Auto`, `Cpu`, `Gpu(usize)`, `Named(String)`; `auto`/`cpu`/`gpu`/`cuda`/`gpu:<n>`/`cuda:<n>`/`Named` 파싱 및 `E005` 검증, 왕복 `Display`)와 5계층 공유 캐시 등을 역의존 없이 공유하기 위한 `Arc<RwLock<BTreeMap<TypeId, Arc<dyn Any + Send + Sync>>>>` 기반 타입 소거 확장 저장소(`get_extension`, `insert_extension`, 재진입 안전 `get_or_try_init_extension`, 락 포이즈닝 `E301`, `Clone` 및 `with_lang`/`with_optional_*` 메타 갱신 시 확장 저장소 공유) 제공(`DQ-79`, `DQ-87`) |
| `processor` | `Processor`, `ProcessorFactory` | 객체 안전·`Send + Sync` 문서 제자리 주석 계약(`process(&self, doc: &mut Document)`, 순차 기본 구현 `bulk_process(&self, docs: &mut [Document])`)과 모델 적재 전 조건부 요구사항 검증 및 인스턴스화 계약(`requires_model_download`, 조건부 `requires`/`provides`, `build`) 정의(`DQ-78`) |
| `requirements` | `Requirement`, `RequirementSet`, `ProcessorSpecEntry`, `ExecutionPlan`, `validate_processor_chain`, `plan_execution_order` | 공백 트림·ASCII 소문자 정규화·공백/제어 문자 `E005` 거부 식별자(`From<ProcessorName>` 포함), 순차 체인 검증기(사전순 `missing: Vec<String>` + `E302`), 그리고 1계층 `ProcessorName::ALL` 순서를 1차 정본으로 삼고 명시적 `requires`/`provides` 간선과 커스텀 프로세서를 `BTreeSet` 기반 결정론적 Kahn 위상 정렬로 처리하는 실행 계획기(중복·누락·자기 의존·순환 즉시 `E302`) 제공(`DQ-82`, `DQ-83`, `DQ-87`) |
| `registry` | `ProcessorRegistry` | 전역 가변 상태와 임포트 부작용을 배제한 `Send + Sync + Clone` 명시적 팩토리 컨테이너(`empty`, `with_builtins`[`Default` 위임], 중복 `E301` 거부 `register`·`register_factory`·원자적 `merge`, 명시적 교체 `register_override`·`merge_override`, 미등록 `E301` 반환 `resolve`). `non_download_variants()`를 통해 3계층 `ResourceRequest::with_external_variants`로 비다운로드 변형을 단방향 동기화(`DQ-77`, `DQ-84`) |
| `builtin` | `PretokenizedTokenizer`, `PretokenizedTokenizerFactory`, `PRETOKENIZED_VARIANT`, `IdentityLemmatizer`, `IdentityLemmatizerFactory`, `IDENTITY_VARIANT` | `ProcessorRegistry::with_builtins()`에 기본 등록되는 비신경망 내장 프로세서 2종 제공. `PretokenizedTokenizer`(`tokenize/pretokenized`)는 기존 문장 무손실 통과, 빈/공백 문서 0문장 통과, 원문 보존·`no_ssplit`·UTF-8 `char` 오프셋(`start_char`/`end_char`)·실제 원문 공백(`spaces_before`/`spaces_after`)·`Sentence::text`/`index` 설정 및 `document_from_tokens` 헬퍼 지원. `IdentityLemmatizer`(`lemma/identity`)는 일반 구문 단어 표면형 복사(`empty_words` 미변경, 빈 표면형 `"_"` 정규화) 및 `pretagged` 조건부 요구사항 지원(`DQ-85`, `DQ-87`) |
| `core` | `Pipeline`, `PipelineOptions`, `PipelineInput`, `PipelineStream`, `DEFAULT_STREAM_BATCH_SIZE` | `#[non_exhaustive]` `Send + Sync` 빌더 `PipelineOptions`(5단계 결정론적 옵션 병합·`device` > `use_gpu` 장치 해석·`use_resources = false` 시 `ProcessorSpec::Default` `E005` 거부·`tokenize_pretokenized` 비다운로드 치환·`allow_unknown_language` 오프라인 폴백), 3단 생성자(`new`, `with_options`, `with_options_and_transport`) 및 직접 조립(`from_processors`, `from_processors_unchecked`), 다형 입력 `PipelineInput`, 단건·부분(`"tokenize"` 시 `"mwt"` 자동 포함, 미로드 `E301`)·CoNLL-U(`ConllReadOptions::default()` 기본 `ignore_gapping = false`, `processors = None` 시 `tokenize`/`mwt` 제외, `E102` 전파) 실행, 배치(`bulk_process`, `bulk_process_with_processors`, `process_many`), `std::thread::scope` 기반 원본 순서 보존 병렬 배치(`bulk_process_parallel`, `num_threads == 0` `E005`), 그리고 `batch_size` 단위 지연 스트리밍(`stream`, `PipelineStream`, `batch_size == 0` `E005`, 스트림 전역 0-based `Sentence::index` 및 `# sent_id` 연속 재부여) 제공(`DQ-88`~`DQ-93`, `DQ-98`) |
| `multilingual` | `MultilingualPipeline`, `MultilingualPipelineOptions`, `LanguageDetector`, `DEFAULT_MULTILINGUAL_CACHE_SIZE` | `Send + Sync` `LanguageDetector` 추상화 및 기본 `"langid"` 파이프라인 어댑터(미등록 `E301`), `#[non_exhaustive]` `MultilingualPipelineOptions`(`max_cache_size == 0` 및 빈 `restrict` 집합 `E005` 거부, `with_allowed_languages` 및 `lang_configs` 키 기반 허용 언어 구성), 표준 라이브러리 기반 스레드 안전 LRU 캐시(`Mutex<LruPipelineCache>` 락 내부 조회·순위 갱신·축출 한정, 락 외부 추론·지연 로딩, 포이즈닝 `E301`, `max_cache_size`·`cached_languages`·`clear_cache`·`get_or_load_pipeline`), `default_processors` 매니페스트 지원 교집합(`models`·`packages`·`optional`·`default_processors` 포함, 0건 `E301`), 단일 `shared_context` 공유, 그리고 3단 생성자(`Arc<dyn ResourceTransport>` 보관)와 정준 언어 코드 정규화·원본 순서 보존 다국어 배치 라우팅(`process`, `bulk_process`, `process_many`) 제공(`DQ-88`, `DQ-94`~`DQ-96`, `DQ-98`) |

- **순수 레지스트리 경계 및 외부 바인딩 배제 (`DQ-77`)**: 미등록 신경망 프로세서 요청은 4계층 하드코딩이나 신규 이연 항목 없이 `StanzaError::Pipeline(E301)`로 일관 반환하며, CoreNLP 변형은 `rej:java-corenlp-bridge`로 영구 배제하고 외부 Python 토크나이저 바인딩(`jieba`, `spacy`, `sudachipy`, `pythainlp`)은 내장 구현 대신 커스텀 `ProcessorFactory` 등록 경계만 개방합니다. 본 8대 모듈과 최상위 `stanza` 파사드 4계층 개통으로 `pipeline` 아크가 완결되며, 후속 5계층 `stanza-nn`과 6계층 `stanza-models`는 본 트레이트와 `ProcessorContext` 확장 저장소 위로 단방향 연결됩니다.

### 3.6 5계층 라이브러리: `crates/stanza-nn` (`nn-1`·`nn-2` 16대 모듈 완결)

`crates/stanza-nn`은 내부 크레이트 가운데 오직 1계층 `stanza-infra`와 2계층 `stanza-doc` 두 종에만 단방향으로 의존하며 3계층 `stanza-resources`와 4계층 `stanza-pipeline`은 참조하지 않습니다(`F-3`, `DQ-100`, `DQ-117`). 외부 의존성은 `candle-core`, `candle-nn`, `safetensors`, `zip`, `serde` 5종을 루트 워크스페이스에서 상속하며 신규 외부 크레이트를 0종으로 유지하고, 모든 외부 구체 타입(`candle_core::*`, `candle_nn::*`, `safetensors::*`, `zip::*`, `serde_json::Value`)을 내부 어댑터 뒤로 완전히 격리했습니다(`DQ-99`, `DQ-102`, `DQ-116`, `DQ-117`). 기본 피처는 `default = []`(순수 Rust CPU)로 고정하고 선택 가속 피처(`cuda`, `metal`)를 제공합니다(`DQ-116`).

| 모듈 | 주요 공개 인터페이스 | 책임 및 확정 계약 |
|---|---|---|
| `device` | `DeviceRequest`, `DeviceKind`, `ComputeDevice`, `DType` | 백엔드 중립 실행 장치(`Auto`, `Cpu`, `Cuda(usize)`, `Metal(usize)`)와 자료형(`F32`, `F64`, `F16`, `BF16`, `I64`, `U32`, `U8`) 정의. 명시적 가속기 요청(`Cuda(n)`, `Metal(n)`) 실패 시 CPU로 조용히 폴백하지 않고 즉시 `StanzaError::Device`(`E402`)를 반환합니다(`DQ-103`, `DQ-116`). |
| `tensor` | `Shape`, `Tensor`, `TensorId`, `GradStore`, `ExecutionMode`, `RngSeed`, `DeterministicRng` | `candle_core::Tensor`를 비공개 필드로 감싸는 `Send + Sync` 텐서 어댑터(`max_keepdim`, 미분 가능 `logsumexp`, `conv1d` 포함), 인덱스 자료형 `U32`/`I64`/`U8` 수용 및 음수·범위 초과 선행 검증(`E401`), 비-스칼라·비-부동소수점·분리 텐서 역전파 선행 차단(`E401`), 결정론적 `GradStore`, 그리고 `#![deny(unsafe_code)]` 표준 라이브러리 기반 결정론적 PRNG(`DeterministicRng`)를 제공합니다(`DQ-104`, `DQ-106`, `DQ-116`). |
| `params` | `ParamId`, `Param`, `LoadReport`, `ParamStore`, `ParamScope` | `Arc<RwLock<BTreeMap<String, Param>>>` 기반 결정론적 파라미터 저장소, 점(`.`) 구분 계층 스코프, 학습 가능·동결(`freeze`/`unfreeze`) 전환, 형상·자료형·장치 사전 검증 후 원자적 갱신 및 엄격 적재(`load_tensors`)를 제공합니다(`DQ-105`). |
| `weights` | `CheckpointValue`, `CheckpointMetadata`, `CheckpointFormat` (`SafetensorsFile`, `SafetensorsBundle`, `PytorchZip`, `PyTorchLegacy`), `TensorInfo`, `CheckpointInspection`, `Checkpoint`, `CheckpointLoadOptions`, `TensorKeyMapper`, `detect_checkpoint_format`, `inspect_checkpoint`, `load_checkpoint`, `save_safetensors`, `save_checkpoint`, `load_pytorch_checkpoint`, `convert_pytorch_to_safetensors` | 정본 `safetensors` 단일 파일 및 번들 디렉토리의 원자적 저장과, 공유 비실행 화이트리스트 Pickle 파서(`weights/pickle_safe.rs`) 기반 PyTorch `.pt` ZIP 리더(`pytorch_zip.rs`) 및 `O-2` 소비 레거시 비-ZIP 순차 컨테이너 리더(`pytorch_legacy.rs`, 매직 `0x1950a86a20f9469cfc6c`, `protocol_version == 1001`, `little_endian == true`, `view_metadata` 3-튜플, 8바이트 `numel` 헤더 대조)를 제공합니다. 비허용 전역 심볼·raw pickle·TAR·자원 상한 초과·`NaN`/`Inf`는 즉시 `E403`으로 차단합니다(`DQ-107`~`DQ-109`, `DQ-116`, `DQ-118`, `DQ-133`, `O-2` 소비, `rej:pickle-execution`). |
| `layers` | `InitStrategy`, `Linear`, `Embedding`, `LayerNorm`, `Activation`, `Dropout`, `LockedDropout`, `WordDropout`, `Conv1d`, `Conv1dConfig`, `TextCnn`, `TextCnnConfig` | 결정론적 초기화 10종(순수 Rust Householder QR `Orthogonal` 포함), PyTorch 레이아웃 `Linear`·`Embedding`·`LayerNorm`·7종 `Activation`, 무상태 드롭아웃 3종(`Dropout`, `LockedDropout`, `WordDropout`), 그리고 `layers/cnn.rs`의 PyTorch `[out_channels, in_channels/groups, kernel_size]` `Conv1d` 및 다중 커널 병렬 `TextCnn`을 제공합니다(`DQ-110`, `DQ-111`, `DQ-116`, `DQ-123`). |
| `optim` | `Optimizer`, `ParamGroupRule`, `StepStats`, `ParamOptimState`, `OptimizerState`, `Sgd`, `Adam`, `AdamW`, `AdaGrad`, `AdaDelta`, `RmsProp`, `OptimizerConfig`, `build_optimizer`, `GradClip`, `clip_gradients`, `GradAccumulator`, `LrScheduler`, `SchedulerState`, `ConstantLr`, `StepLr`, `LinearWarmupCosineLr`, `PlateauMode`, `ReduceOnPlateauLr` | 순수 Rust 6종 옵티마이저(`Adam`/`AdamW`의 선택 `amsgrad` 및 `safetensors`+JSON 체크포인트 상태 왕복 포함), 6종+`amsgrad`/`amsgradw` 별칭 `build_optimizer` 팩토리, 파라미터 부분 갱신 전 전체 기울기·결과 유한성 검증(`E405`), 저정밀 `F16`/`BF16`→`F32` 노름 승격 `clip_gradients`, `GradAccumulator`, 그리고 통합 `LrScheduler` 4종을 제공합니다(`DQ-99`, `DQ-112`, `DQ-113`, `DQ-116`). |
| `rnn` | `PackedSequence`, `pack_padded_sequence`, `pad_packed_sequence`, `LstmConfig`, `LstmState`, `BiLstm`, `HighwayLstmConfig`, `HighwayLstm`, `CharModelConfig`, `CharacterModel` | 가변 길이 패킹 표현(`PackedSequence`, 경계 위반 `E404`), PyTorch `[i, f, g, o]` 게이트·`h_{t-1}` 전용 변분 `rec_dropout`·`initialize_forget_gate_bias`를 갖춘 무상태 `BiLstm`, 가산 잔차 게이트(`h + sigmoid(gate[l](x)) * highway_func(highway[l](x))`, `lstm.{l}`·`highway.{l}`·`gate.{l}`) `HighwayLstm`, 그리고 `attention` 분기와 `char_emb`·`char_attn`·`charlstm`·`charlstm_{h,c}_init` 키 규약을 따르는 `CharacterModel`을 제공합니다(`DQ-119`, `DQ-120`, `DQ-133`). |
| `biaffine` | `PairwiseBilinear`, `BiaffineScorer`, `PairwiseBiaffineScorer`, `DeepBiaffineConfig`, `DeepBiaffineScorer` | 원본 출력 축 순서(`[B, L1, L2, out]` 쌍별 / `[B, L, out]` 비-쌍별)와 `W1`·`W2`·`W_bilin` 파라미터 키, `pairwise: bool` 분기를 따르는 의존 구문·품사 태깅용 바이아파인 스코어러를 제공합니다(`DQ-121`, `DQ-133`). |
| `crf` | `CrfConfig`, `ViterbiPath`, `LinearChainCrf` | 원본 `_transitions[from, to]`(별도 시작·종료 전이 없음), `batch_average: bool`(기본 `true`), `pad_mask`(`1` = 패딩, `0` = 유효) 정본 계약 및 `lengths` 편의 진입점을 갖춘 미분 가능 로그 공간 Forward NLL 손실과 결정론적 Viterbi 디코더를 제공합니다(`DQ-122`, `DQ-133`). |
| `seq2seq` | `AttentionKind`, `BasicAttention`, `Seq2SeqConfig`, `Seq2SeqEncoded`, `Seq2SeqEncoder`, `Seq2SeqDecoder`, `BeamSearchConfig`, `BeamHypothesis`, `forward_train`, `decode_greedy`, `decode_beam` | `AttentionKind`(`SoftDot` 기본, `Mlp`, `Linear`, `Deep`) 4종과 `pad_mask`를 지원하는 `BasicAttention`, 양방향 LSTM 인코더·어텐션 디코더·교사 강요 학습 순방향(`forward_train`), 탐욕 디코딩(`decode_greedy`), 그리고 `length_penalty = 0.0`·`early_stopping = true` 기본값 기반 결정론적 빔 서치(`decode_beam`)를 제공합니다(`DQ-123`, `DQ-133`). |
| `mst` | `chuliu_edmonds`, `chuliu_edmonds_one_root`, `chuliu_edmonds_tensor`, `chuliu_edmonds_one_root_tensor` | `scores[dep][head]`(`0` = `ROOT`) 축 방향과 반복 Tarjan SCC 순환 수축 기반 순수 `std` 최대 신장 유향 트리 디코더, 그리고 `spread = (max_finite - min_finite).abs() + 1.0` 루트 열 재가중을 통해 임의 부호 행렬에서도 UD 단일 루트(`DQ-40`) 최적성을 보장하는 `chuliu_edmonds_one_root`을 제공합니다(`DQ-124`, `DQ-133`). |
| `pretrain` | `PretrainTextOptions`, `Pretrain` | 2계층 `Vocab`과 2D 부동소수점 임베딩 행렬을 소유하며 4종 체크포인트 통합 적재(`Pretrain::load`), 2열 헤더 생략·`VOCAB_PREFIX` 4행 선두 0 벡터·`max_vocab` 총 상한·`"<unk>"`→`UNK_ID` 적재·단어 내 공백 `"\u{00a0}"` 치환을 지원하는 `std` 평문 로더(`from_text_reader`), `to_embedding_layer`, 정본 저장(`save_safetensors`, `save_bundle`)을 제공합니다(`DQ-125`, `DQ-133`). |
| `charlm` | `CHARLM_START`, `CHARLM_END`, `CharLmDirection`, `CharLmConfig`, `CharLm` | 최상위 `'state_dict'`와 트레이너 래퍼 `'model'` 중첩 구조를 모두 자동 인식하는 `CharLm::load`, `CHARLM_START = "\n"`·`CHARLM_END = " "` 경계 문자와 후방 단어·문자 동시 역전 및 오프셋 역전 규약의 `build_char_representation`/`hidden_representations`, 그리고 학습용 `forward_logits`를 제공합니다(`DQ-126`, `DQ-133`). |
| `cache` | `CacheKey`, `CacheStats`, `FoundationCache` | 표준 라이브러리(`Arc`, `RwLock`, `Mutex`, `BTreeMap`)만으로 구현한 2단계 키 단위 싱글플라이트 공유 캐시(`Send + Sync + 'static`). `Pretrain`, `CharLm`, `Arc<dyn ContextualEmbedder>` 3종 슬롯을 관리하며 전역 `RwLock` 단기 점유 + 키별 `Mutex` 병렬 로딩, 실패 비캐싱, 포이즈닝 `E403`, 정규화 경로·실행 장치 복합 키 분리를 제공합니다(`DQ-127`). |
| `transformer` | `ContextualEmbedder`, `SubwordBatch`, `SubwordPoolingStrategy`, `pool_subwords_to_words`, `SlidingWindowConfig`, `split_into_windows`, `merge_window_embeddings`, `LayerMixMode`, `LayerMix`, `TransformerConfig`, `TransformerEmbeddings`, `MultiHeadSelfAttention`, `TransformerEncoderLayer`, `TransformerEncoder`, `SubwordTokenizer`, `TokenizedSentence`, `VocabSubwordTokenizer`, `TransformerEmbedder`, `LoraBiasMode`, `LoraConfig`, `LoraLinear`, `LoraAdapter`, `normalize_lora_key` | 객체 안전 `ContextualEmbedder`, `Last` 기본 서브워드 풀링, 기본 중복 `20` 슬라이딩 윈도우, 잔차 가중 평균 `WeightedLastK(k)` `LayerMix`, Hugging Face BERT/RoBERTa 정본 `state_dict` 경로를 준수하는 순수 어댑터 `TransformerEncoder`·플러그형 `SubwordTokenizer`·`TransformerEmbedder`, 그리고 `peft_config.py` 정본 기본값(`rank = 64`, `alpha = 128.0`, `dropout = 0.1`, 4종 `target_modules`)·무손실 `merge_weights`/`unmerge_weights`·`"base_model.model."` 자동 정규화 `LoraAdapter`를 제공합니다(`DQ-128`~`DQ-130`, `DQ-133`). |
| `parity` | `Tolerance`, `ParityDiff`, `ParityReport`, `GoldenCase`, `compare_tensor`, `compare_tensor_maps`, `verify_golden_case` | `F32` 순방향(`1e-5`/`1e-4`)·역방향(`1e-4`/`1e-3`) 허용 오차 기반 오프라인 골든 텐서 패리티 검증 하네스. `nn-1` 기초 레이어·옵티마이저에 이어 `nn-2` 복합 블록(`BiLstm`, `HighwayLstm`, `CharacterModel`, `Biaffine`, `LinearChainCrf`, `Seq2Seq`, `Conv1d`/`TextCnn`, `Chu-Liu/Edmonds`, `Pretrain`, `CharLm`, `TransformerEncoder`+`LayerMix`+풀링, `LoraLinear` 병합·분리 동등성 및 동결 베이스 기울기 0) 전 영역을 검증합니다(`DQ-114`, `DQ-131`). |

- **5계층 완결 및 상위 계층 연계 경계 (`DQ-118`, `DQ-127`, `DQ-129`, `DQ-133`, `O-2` 닫힘, 원장 169건 동결)**:
  - `O-2`(레거시 비-ZIP `.pt` 안전 리더 확장)는 `nn-2`에서 `weights/pytorch_legacy.rs`와 `CheckpointFormat::PyTorchLegacy`로 소비·닫힘(`status = "닫힘"`, `reason = "소비"`) 처리되었습니다.
  - `FoundationCache`와 4계층 `ProcessorContext` 확장 저장소(`DQ-79`) 사이의 연결 헬퍼는 `F-3` 단방향 경계를 지키기 위해 6계층 `stanza-models`에 위임합니다(`DQ-127`).
  - 외부 토크나이저 크레이트에 의존하지 않고 `SubwordTokenizer` 플러그형 트레이트 경계를 개방하여, 향후 6계층 `stanza-models`에서 실제 Hugging Face `tokenizer.json` 로더를 어댑터로 주입할 수 있도록 준비했습니다(`DQ-129`).

### 3.7 6계층 라이브러리: `crates/stanza-models` (`models-1`~`models-3` 15대 모듈 완결)

`crates/stanza-models`는 내부 크레이트 가운데 1~5계층(`stanza-infra`, `stanza-doc`, `stanza-resources`, `stanza-pipeline`, `stanza-nn`)에만 단방향으로 의존하며, 외부 크레이트는 이미 승인된 `serde`와 `serde_json` 2종만 연결하여 워크스페이스 신규 외부 크레이트를 0종으로 유지합니다(`F-3`, `DQ-134`, `DQ-136`, `DQ-148`, `DQ-160`). 모든 공개 모델·프로세서·팩토리는 `Send + Sync`를 만족하며 `serde_json::Value` 등 외부 구체 타입과 에러를 공개 시그니처에서 완전히 배제합니다. 기본 CPU 피처(`default = []`)와 선택 가속 피처(`cuda = ["stanza-nn/cuda"]`, `metal = ["stanza-nn/metal"]`)를 제공합니다.

| 모듈 | 주요 공개 인터페이스 | 책임 및 확정 계약 |
|---|---|---|
| `bridge` | `device_spec_to_request`, `resolve_compute_device`, `foundation_cache_from_context`, `primary_model_path`, `optional_model_path`, `dependency_path`, `pretrain_path`, `forward_charlm_path`, `backward_charlm_path`, `bert_model_dir_from_config`, `load_lora_adapter_from_path`, `load_transformer_embedder`, `load_transformer_embedder_with_lora`, `get_or_load_contextual_embedder` | 4계층 `DeviceSpec`·`ProcessorContext`·`ProcessorConfig`를 5계층 `ComputeDevice`·`FoundationCache`·`ContextualEmbedder`로 단방향 연결합니다. 가속 피처 미활성 상태에서 명시적 GPU 요청 시 즉시 `E402`를 반환하며, 로컬 Hugging Face 디렉토리에서 `model_type`(`bert`, `roberta`, `xlm-roberta`, `electra`, `camembert`)별 `position_offset`과 가중치 접두사 제거를 자동 처리하고 `bert_hidden_layers` 정본 키로 층 혼합을 지원합니다. 공유 베이스 백본을 오염시키지 않도록 `'bert_lora'` 적용 임베더를 `(canonical_model_dir, canonical_lora_ckpt_path)` 독립 캐시 키로 격리합니다(`DQ-137`, `DQ-150`, `DQ-159`). |
| `common` | `ConfigReader`, `TokenVocab`, `Seq2SeqVocab`, `DeltaVocab`, `WordVocabAdapter`, `extract_vocab`, `extract_word_vocab_with_ignore`, `extract_char_vocab`, `extract_composite_vocab`, `extract_multi_vocab`, `save_model_bundle`, `load_model_bundle`, `sort_by_length_desc`, `unsort_vec`, `chunk_by_max_tokens` | 강타입 체크포인트 설정 리더, 6계층 전용 경량 어휘 어댑터(`TokenVocab` 2-접두어 및 `zh`/`ja`/`ko` 공백 제거 정규화, `Seq2SeqVocab` 4-접두어, 추론 시 OOV 임시 확장용 `DeltaVocab`, `WordVocabAdapter` `ignore`→`EMPTY_ID` 매핑), 정본 `safetensors` 번들·`.pt` 입출력, 그리고 결정론적 길이 정렬·복원·토큰 예산 미니배칭을 제공합니다(`DQ-138`, `DQ-147`). |
| `subword` | `HfSubwordTokenizer`, `load_hf_transformer_config` | 외부 토크나이저 크레이트 없이 순수 Rust(`#![deny(unsafe_code)]`, `Send + Sync`)로 Hugging Face `tokenizer.json`(Normalizer, PreTokenizer, WordPiece·BPE·Unigram, `added_tokens`, `post_processor`)을 파싱·실행하여 5계층 `SubwordTokenizer` 트레이트를 구현합니다. 빈 토큰 증발 단어는 원본 `fix_blank_tokens` 규약대로 `"-"`로 보정하며, 손상 JSON 또는 미지원 `model.type`은 즉시 `E406`으로 거부합니다(`DQ-149`, `DQ-159`). |
| `tokenize` | `TokenizerConfig`, `TokenizerModel`, `TokenizeProcessor`, `TokenizeProcessorFactory`, `LexiconDict`, `DEFAULT_FEAT_FUNCS`, `LABEL_*` | 원본 `tokenization/model.py` 정본 구조(`embeddings` + 선택적 전방 `CharLm` + `rnn` + 선택적 `conv_res`/`hier_conv_res` + 독립 1-출력 `tok_clf`/`sent_clf`/`mwt_clf` + 선택적 `hierarchical` 게이팅 + `logsigmoid` 3/5-클래스 출력, `CrossEntropyLoss(ignore_index=-1)`)와 외부 `regex` 없는 순수 `std` 자질·구조 자질 4종·이메일/URL 보호 스캐너, 단락 분할·`no_ssplit`·무손실 UTF-8 오프셋·`misc = "MWT=Yes"` 표지를 제공합니다(`DQ-139`, `DQ-147`). |
| `mwt` | `MwtConfig`, `MwtModel`, `MwtProcessor`, `MwtProcessorFactory` | `Seq2Seq` + `dict_only` + `force_exact_pieces`(`CharacterClassifier`) 분기와 `dict_expansion` 3단계 대소문자 보존 규칙을 구현합니다. `misc`의 `MWT=Yes` 표지 토큰만 확장한 뒤 표지를 제거하고 `TokenId::Range`를 부여하며, `manual_expansion` 및 기존 다중어 토큰을 보존한 채 문장 전체 ID를 1부터 연속 재부여하고 `empty_words`는 변경하지 않습니다(`DQ-140`, `DQ-147`). |
| `lemma` | `LemmaConfig`, `EditOperation`, `LemmaModel`, `LemmaProcessor`, `LemmaProcessorFactory`, `LemmaClassifierConfig`, `LemmaClassifierKind`, `LemmaClassifierModel` | `pos_embedding` 인코더 시퀀스 선두(`dim=1`, 위치 `0`) 프리펜드, `edit_clf`(`none=0`, `identity=1`, `lower=2`) + `MixLoss`, `copy_gate` 및 `DeltaVocab` 복사(`use_pos=true` 시 위치 `0` 복사 차단), `std` 기반 LRU 캐시(기본 10,000건), `dict_only` 분기, 순수 `std` RFC 1952+1951 GZIP Inflate 기반 `dicts_version == 3` 적재(`v2` pickle `E403`), 조건부 `requires`, 그리고 `lemma::contextual`(`LemmaClassifierLSTM` BiLSTM·인과 Multi-Head Self-Attention 및 `LemmaClassifierWithTransformer`, 정본 번들 `contextual.{i}.*` 왕복, `List`-in-`.pt` `E406` 안내, `drop_contextual` LRU 제외, 역순 우선순위 후처리)을 완결 제공합니다(`DQ-141`, `DQ-147`, `DQ-151`, `DQ-159`). |
| `pos` | `PosConfig`, `TagColumnLink`, `PosModel`, `PosProcessor`, `PosProcessorFactory`, `PosBatchLogits`, `PosGoldTags`, `PosPrediction`, `remap_legacy_state_dict` | `v1.15.1` `tag_columns` 정본 파라미터 키와 구버전 키 무손실 자동 매핑(`remap_legacy_state_dict`), `word_emb`→`pretrain`→`char`/`charlm`→`bert` 연결, `xpos` 단일·복합(`CompositeVocab`) 분기, `share_hid` 대 `BiaffineScorer`(`TagEmb`/`Hidden`), `CrossEntropyLoss(ignore_index=0)` 합산 손실, 그리고 `bridge` 로컬 HF/격리 `'bert_lora'` 연동을 제공합니다(`DQ-142`, `DQ-134`, `DQ-147`, `DQ-150`). |
| `depparse` | `DepparseConfig`, `DepparseModel`, `DepparseProcessor`, `DepparseProcessorFactory`, `DepparseWordInput`, `DepparseGoldArc`, `DepparsePrediction`, `DepparseBatchScores`, `HeadConstraintViolation`, `deprel_constraint_group`, `find_head_constraint_violations`, `resolve_head_constraint_violations` | 가상 `ROOT_ID` 선두 배치, `pretrain`→`word_emb`→`lemma_emb`→`pos_emb`→`ufeats/pos_emb`(`compat_duplicate_pos_for_ufeats` 기본 `true`)→`char`/`charlm`→`bert` 연결, `DeepBiaffineScorer` 및 `use_arc_embedding` 분기, `linearization`·`distance` 보조 스코어러 및 4항 단어 정규화 손실(`ignore_index=-1`), 대각선 `-inf` 마스킹 + `log_softmax(dim=2)` + `chuliu_edmonds_one_root`, `v1.15.1` `resolve_head_constraints`(최대 5회 CLE 재탐색), `enforce_root_deprel` Level-2 UD 보증, `bridge` 로컬 HF/격리 `'bert_lora'` 연동, 그리고 CoreNLP `converter` 배제 및 조건부 `pretagged` 요구사항을 제공합니다(`DQ-143`, `DQ-134`, `DQ-147`, `DQ-150`). |
| `ner` | `NerConfig`, `NerModel`, `NerProcessor`, `NerProcessorFactory`, `DEFAULT_NER_BATCH_SIZE`, `DEFAULT_NER_MAX_BATCH_WORDS`, `basic_to_bio`, `to_bio2`, `bio2_to_bioes`, `fix_singleton_tags`, `merge_tags`, `remap_legacy_ner_state_dict`, `is_basic_scheme`, `is_bio_scheme` | `word_emb (+ delta_emb)`→`bert`→`charlm`/`charmodel` 연결, `delta_emb` 미등록 단어 `PAD_ID` 마스킹, `input_transform`, 다중 컬럼 `tag_clfs.{i}`·`crits.{i}`·`connect_output_layers`, 구버전 단일 컬럼(`tag_clf`/`crit`) 자동 리매핑, `VOCAB_PREFIX_SIZE(4)` 미만 보정 및 `fix_singleton_tags`, BIO·BIOES 변환, 다중 NER 모델 우선순위 원자적 스팬 병합(`merge_tags`)과 `token.ner`·`token.multi_ner` 기록 및 `Sentence::build_ents()` 호출, 그리고 선택 `max_sentence_length` 청크 분할·재결합을 제공합니다(`DQ-152`, `DQ-159`). |
| `sentiment` | `SentimentConfig`, `SentimentModel`, `SentimentProcessor`, `SentimentProcessorFactory`, `ClassifierModelType`, `ConvFilterSpec`, `ExtraVectorsMode`, `WordVecType`, `DEFAULT_SENTIMENT_BATCH_SIZE` | `ModelType::Cnn`(`unk` 학습 파라미터, `extra_embedding` `NONE`/`SUM`/`CONCAT` 및 `extra_wordvec_max_norm`, `charlm` 및 선택적 투영, `bert`·`bert_layer_mix`·격리 `'bert_lora'`, 2층 양방향 `bilstm`, 1D `Conv1d` 및 2D `(h, w)` 스트라이드 합성곱, `maxpool_width`, `fc_layers`)과 `TreeEmbedding` 기반 `ModelType::Constituency`(`ConstituencyClassifier`, 3종 체크포인트 왕복 및 `forward_loss_trees` 학습, `SentimentProcessorFactory::requires` 조건부 `[tokenize, pos, constituency]` 분기)를 단일 구조체에서 모두 구현합니다. `use_elmo == true`와 비정수 레이블은 즉시 `E406`으로 거부하며, `Sentence::set_sentiment`를 통해 `# sentiment = <n>` 주석을 동기화합니다(`DQ-153`, `DQ-159`, `DQ-163`, `DQ-169`). |
| `langid` | `LangIdConfig`, `LangIdModel`, `LangIdProcessor`, `LangIdProcessorFactory`, `clean_text`, `normalize_langid_code`, `DEFAULT_LANGID_BATCH_SIZE`, `DEFAULT_LANGID_MAX_SEQ_LENGTH`, `LANGID_PAD_TOKEN`, `LANGID_UNK_TOKEN` | 원본 `LangIDBiLSTM`(`char_embeds`→다층 양방향 `lstm`→`hidden_to_tag`→시간축 합산 `sum_dim(1)`)과 `.pt` 최상위 키(`model_state_dict`, `char_to_idx`, `tag_to_idx`, `num_layers`, `embedding_dim`, `hidden_dim`, 선택 `loss_train.weight`), 순수 `std` `clean_text`(4종 패턴 + 유니코드 이모지·픽토그램 치환), 정규화 교집합 `lang_subset` 마스킹(빈 부분집합 및 빈 교집합 `E406` 거부), 빈 텍스트 `<PAD>` 1토큰 안전 추론, 접두사 유무 옵션 별칭, 그리고 4계층 `MultilingualPipeline` 기본 `LanguageDetector` 무수정 개통(`name = "langid"`, `requires = []`, `provides = [langid]`)을 제공합니다(`DQ-154`, `DQ-159`). |
| `morphseg` | `MorphSegConfig`, `MorphSegModel`, `MorphSegProcessor`, `MorphSegProcessorFactory`, `DEFAULT_MORPHSEG_DELIMITER`, `DEFAULT_MORPHSEG_BATCH_SIZE`, `MORPHSEG_BMES_TAGS`, `build_default_bmes_vocab`, `encode_morphemes_to_bmes`, `decode_bmes_morphemes`, `is_punctuation_only` | 외부 패키지 의존 없이 순수 Rust로 문자 `Embedding`(`char_emb.weight`)→`Dropout`→다층 양방향 `BiLstm`(`encoder.*`)→`Dropout`→`Linear`(`tag_clf.{weight, bias}`) + 선택적 `LinearChainCrf`(`crf._transitions`) 기반 BMES 경계 태깅 모델을 구현합니다. 기본 구분자 `" @@"`, `lowercase` 기본 `true`, 구두점·단일 문자 비분절 보존, 빈 분절 시 원표면형 폴백, `Word::set_morphemes` 기록(`empty_words` 비변경), 그리고 3종 체크포인트 왕복 호환을 제공합니다(`DQ-155`, `DQ-159`). |
| `constituency` | `BinarizeDirection`, `BinarizeOptions`, `binarize`, `debinarize`, `collapse_unary`, `uncollapse_unary`, `Transition`, `TransitionScheme`, `ParserState`, `ConstituencyConfig`, `ConstituencyVocabs`, `ConstituencyComposition`, `ConstituencyModel`, `ConstituencyEnsemble`, `ParseResult`, `ScoredTree`, `TreeEmbeddingConfig`, `TreeEmbedding`, `ConstituencyProcessor`, `ConstituencyProcessorFactory` | `rej:java-corenlp-bridge`에 따라 Java CoreNLP·Protobuf 결합을 배제하고 순수 Rust `ParseResult`/`ScoredTree`와 이진화·역이진화(`tree_ops`), `Dummy` 마커 기반 5종 전이·6종 `TransitionScheme` N항 전이 엔진(`transition`, 불법 전이·미완결 마감 `E406`), 6종 `ConstituencyComposition`·2종 `LSTMTreeStack`·단일 및 가중 합산 앙상블(`sum_m logits_m + einsum("BTM,MT->BT", logits, weighted_sum)`)·교사 강요 `forward_loss`·3종 체크포인트 왕복(`model`), 4개 설정(`all_words`, `backprop`, `node_attn`, `top_layer`) 기반 `TreeEmbedding`, 그리고 `pretagged` 조건부 `requires`·XPOS/UPOS 분기·`# constituency` 주석 동기화·`empty_words` 비변경 `ConstituencyProcessor`를 제공합니다(`DQ-161`, `DQ-162`, `DQ-163`, `DQ-169`). |
| `coref` | `CorefConfig`, `CorefModel`, `CorefDocInput`, `CorefGoldAnnotation`, `CorefForwardOutput`, `CorefDocMention`, `cluster_mentions`, `cluster_word_heads`, `extract_mention_text`, `select_representative_mention`, `sigmoid_focal_loss`, `CorefProcessor`, `CorefProcessorFactory` | 원본 Word-Level Coref 6대 서브모듈(`we.*`, `rough_scorer.*`, `pw.*` [`genre_emb` 보존], `a_scorer.*`, `sp.*`, `zeros_predictor.*`)과 기본값(`bert_window_size = 512`, `rough_k = 50`, `max_span_len = 64`, `singletons = true`, `full_pairwise = true`, `bce_loss_weight = 0.5`), 이중 문맥 인코딩 경로(로컬 HF `HfSubwordTokenizer` + `embed_subwords` 및 토크나이저 없는 `embed_sentences` 1:1 폴백), `CorefLoss` + 스팬 CE + 선택적 `sigmoid_focal_loss` 학습, 3종 체크포인트 왕복, 결정론적 `cluster_mentions`, MWT·`spaces_after` 존중 `extract_mention_text`, 대표 멘션 선정, 일반 단어 `CorefChain`/`CorefAttachment` 양방향 동기화(`empty_words` 비변경), 그리고 문서 단위 완전 격리 `bulk_process`를 제공합니다(`DQ-164`, `DQ-165`, `DQ-169`). |
| `registry` | `register_ud_models`, `register_applied_models`, `register_structure_models`, `register_models`, `default_registry`, `default_pipeline_options`, `default_multilingual_options` | 전역 가변 상태 없이 핵심 UD 5종(`register_ud_models`), 응용 4종(`register_applied_models`), 구조·문서 2종(`register_structure_models`)을 합쳐 1계층 `ProcessorName::ALL` 표준 11종 신경망 팩토리 전체를 원자적으로 등록(중복 `E301`)하고, 4계층 내장 프로세서 2종을 포함한 총 13종 기본 레지스트리와 단일·다국어 파이프라인 옵션 빌더를 제공합니다(`DQ-144`, `DQ-156`, `DQ-166`). |

- **6계층 완결 동결 및 후속 아크 확장 경계 (`DQ-160`~`DQ-169`, 원장 217건 공식 동결)**:
  - 동결된 1~5계층 크레이트를 한 줄도 수정하지 않고 `constituency`·`TreeEmbedding`·`sentiment::ModelType::Constituency`·`coref`, 15대 모듈·표준 11종 일괄 레지스트리, 최상위 `stanza` 파사드 6계층 최종 개통(루트 대표 기호 29종), 그리고 오프라인 E2E 통합 테스트(`tests/models_structure_facade.rs`)를 완료하여 6계층 `stanza-models` 아크 전체를 공식 동결했습니다(`DQ-160`~`DQ-169`).
  - 후속 아크에서는 7계층 `crates/stanza-query`(순수 Rust `Semgrex`, `Ssurgeon`, `Tsurgeon`, `TokensRegex`, UD Enhancer)와 8계층 `crates/stanza-training`(학습 루프, 데이터셋 준비, 평가 유틸)을 순차 착공합니다.

### 3.8 7계층 라이브러리: `crates/stanza-query` (`query-1` 5대 모듈 1차 완결)

`crates/stanza-query`는 `F-3` 단방향 계층 불변식에 따라 내부 크레이트 가운데 오직 1계층 `stanza-infra`와 2계층 `stanza-doc` 두 종에만 단방향으로 의존하며 3~6계층 크레이트는 전혀 참조하지 않습니다(`DQ-170`). 외부 의존성은 이미 승인된 `serde`와 `query-1`에서 신규 승인한 최소 피처 `regex = "1"`(실측 `v1.13.2`, 최소 피처 7종) 두 종으로 한정하고, `regex::Regex`와 `regex::Error` 등 외부 구체 타입을 `matcher.rs` 내부로 완전히 격리했습니다(`DQ-172`, `DQ-185`). 모든 공개 타입과 컴파일된 패턴 객체는 `#![deny(unsafe_code)]` 아래 불변 `Send + Sync`를 만족하며, 프로덕션 경로와 `cargo xtask ci` 전 구간에서 JVM이나 `CORENLP_HOME`에 전혀 의존하지 않는 100% 오프라인 순수 Rust 실행과 내장 Java CoreNLP 실측 골든 픽스처 패리티 전략을 채택했습니다(`rej:java-corenlp-bridge`, `DQ-184`, `DQ-185`).

| 모듈 | 주요 공개 인터페이스 | 책임 및 확정 계약 |
|---|---|---|
| `matcher` | `RegexFlags`, `StringMatcher` | `regex::Regex`와 `regex::Error`를 내부로 완전 격리한 선형 시간 문자열·정규식 술어. CoreNLP 기본 전체 일치(`full_match = true`, `\A(?:...)\z`)와 부분 일치, 대소문자 무시·멀티라인·`.` 개행 플래그, 부정·논리 조합, 캡처 추출을 제공하며 lookaround·역참조 등 미지원 PCRE/Java 문법은 `StanzaError::QueryParse`(`E501`)로 명시 거부합니다(`DQ-172`, `DQ-173`). |
| `attr` | `AttrKey`, `WordView<'a>`, `SentenceView<'a>` | 동결된 2계층 `Sentence`의 단일 소유 모델(`Word`에는 `ner`가 없고 소속 `Token`에 보관됨)을 수정하지 않고 일반 단어와 `empty_words`의 속성을 $O(1)$로 연계 조회하는 인덱스 뷰. `pos`/`tag`/`xpos`↔`Word::xpos`와 `cpos`/`upos`↔`Word::upos` 엄격 분리, 개별 형태소 자질(`feats.<Key>`), MWT 메타(`is_mwt`, `is_first_mwt`, `mwt_text`, `mwt_misc`), 그리고 CoreNLP `ChunkAnnotationUtils.getTokenText` 인접 오프셋 무공백 결합 규칙을 제공합니다(`DQ-173`). |
| `tokensregex` | `TokensRegexOptions`, `TokensRegexGroup`, `TokensRegexMatch`, `TokensRegexSentenceResult`, `TokensRegexDocResult`, `TokensRegexPattern`, `TokensRegexMatcher`, `process_doc`, `process_doc_with_options` | CoreNLP TokensRegex 토큰 시퀀스 DSL 렉서·파서·컴파일러와 결정론적 백트래킹 실행기. `[...]` 토큰 술어, 축약 리터럴·`/regex/`, 와일드카드 `[]`, 내부 `&`·`|`·`!`·괄호, 캡처 `(...)`·비캡처 `(?:...)`·명명 캡처 `(?$name ...)`, 탐욕·비탐욕 수량자, `^`·`$` 앵커, 숫자 비교 연산자, `Sentence::words()` 대상 비중첩(`find_sentence`)·전체 일치(`matches_full`)·중첩(`find_overlapping`) 탐색, 영폭 무한 루프 차단 및 `max_steps` 초과 `E502` 가드를 제공합니다(`DQ-174`~`DQ-176`, `DQ-184`). |
| `semgrex` | `GraphViewMode`, `GraphLayer`, `DependencyEdge`, `GraphNode`, `DependencyGraph`, `SemgrexOptions`, `SemgrexNamedNode`, `SemgrexNamedRel`, `SemgrexNamedEdge`, `SemgrexVarString`, `SemgrexMatch`, `SemgrexPatternResult`, `SemgrexSentenceResult`, `SemgrexStats`, `SemgrexDocResult`, `SemgrexPattern`, `SemgrexMatcher`, `process_doc`, `process_doc_with_options` | 2계층 `WordId` 정본 식별자 기반 Basic·Enhanced UD 다중 그래프 어댑터(`Auto` 기본값, 다중 루트·순환·Empty Node 지원, Enhanced 부재 시 `GraphViewMode::Enhanced` 또는 `@enhanced` 요청 즉시 `E502`), CoreNLP 정본 연산자 전수(`<`, `>`, `>>`, `<<`, `x>>`, `x,y>>`, `x<<`, `x,y<<`, `<>`, `==`, `$+`, `$-`, `$++`, `$--`, `.`, `..`, `-`, `--`, `>++`, `>--`, `<++`, `<--`), `@basic`/`@enhanced` 괄호 상속·병렬 미상속, 명명 간선 `=edgeName`·`~relnName`, `morphofeatures:{...}`, `#groupNum%varName`, `:: uniq`/`sort`/`rsort`, 방문 집합 기반 순환 안전 탐색, `max_steps` `E502` 가드, 그리고 `find`/`dedup_by_match_node` 이중 정책을 제공합니다(`DQ-177`~`DQ-179`, `DQ-184`). |
| `ssurgeon` | `AddPosition`, `SplitPiece`, `AddNodePrototype`, `SsurgeonEdit`, `SsurgeonOptions`, `SsurgeonRuleSpec`, `SsurgeonPattern`, `SsurgeonRuleSet`, `SsurgeonSentenceReport`, `SsurgeonDocResult`, `parse_ssurgeon_edits`, `process_doc`, `process_doc_with_report`, `process_doc_with_options` | `lemmatize`를 `E501`로 명시 거부하고 순수 그래프·속성·MWT 편집 연산 18종 전수(간선 6종, 속성 1종 `editNode`, 구조·루트·MWT·인덱스 11종)와 텍스트 블록 스크립트 파서를 제공합니다. 복제 `DependencyGraph` 위 반복 수렴 실행, `max_iterations` 및 `setRoots` 미존재 노드 `E502`, 문장 단위 트랜잭션 비오염 보증, `combineMWT` 변경 보고 보정, 동결 2계층 공개 API만의 1-indexed `TokenId`/`WordId`/`head`/`deps` 연속 재정렬·`empty_words`·주석 보존 역반영, 그리고 선택적 UD Level 2 검증(`validate_after_edit`)을 제공합니다(`DQ-180`~`DQ-182`, `DQ-184`). |

- **`query-1` 공식 동결 및 `query-2` 확장 경계 (`DQ-170`~`DQ-185`, 원장 236건 공식 동결)**: 7계층 1차 페이즈(`query-1`)는 `STOP-0` 사후 판정 5건(`DQ-185` 신설 및 관련 결정 10건 보강) 전사까지 마치고 `matcher`, `attr`, `tokensregex`, `semgrex`, `ssurgeon` 5대 모듈과 최상위 파사드 대표 기호 14종 개통 및 오프라인 E2E 통합 테스트(`tests/query_graph_facade.rs`)를 공식 동결했습니다. 후속 `query-2` 페이즈에서 `tsurgeon`(구문 트리 패턴·재작성)과 `enhancer`(UD Enhanced 의존 그래프 생성기) 2대 모듈을 비파괴적으로 증설하여 7대 모듈 구조를 완성합니다.

### 3.9 거버넌스 및 CI 도구: `xtask`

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
| `StanzaError::Tree` | `E103` | 2계층 구문 트리(`Tree`)·PTB S-expression 구문 오류 및 `# constituency` 파싱 오류(1-indexed `line`, `column` 포함) | `None` |
| `StanzaError::Vocab` | `E104` | 2계층 어휘 사전(`Vocab`·`CompositeVocab`·`MultiVocab`) 범위 초과 및 손상 JSON 무결성 오류 | `None` |
| `StanzaError::Resource` | `E201` | 3계층 리소스 해석·언어·패키지·다운로드 정책(`DownloadMethod`)·캐시 경로 탈출 및 누락 모델 오류 | `None` |
| `StanzaError::Manifest` | `E202` | 3계층 `resources_<ver>.json` 파싱·스키마 위반·별칭/의존성 순환·잘못된 MD5 16진수 및 참조 무결성 오류 | `None` |
| `StanzaError::Network` | `E203` | 3계층 원격 HTTP 전송·프록시·리다이렉트·타임아웃·비-2xx 상태 코드 및 `Content-Length` 절단 오류 (`status: Option<u16>`) | `None` (외부 `ureq` 에러 격리) |
| `StanzaError::Checksum` | `E204` | 3계층 로컬 캐시 또는 다운로드 아티팩트 MD5 무결성 불일치 (`expected`, `actual` 보유) | `None` |
| `StanzaError::Archive` | `E205` | 3계층 ZIP 아카이브 손상·Zip Slip 경로 탈출·심볼릭 링크/특수 파일·Zip Bomb 상한 초과·덮어쓰기 거부 | `None` (외부 `zip` 에러 격리) |
| `StanzaError::Pipeline` | `E301` | 4계층 파이프라인 오케스트레이션 일반 오류, 미등록·중복 레지스트리 항목, 컨텍스트 확장 저장소 락 포이즈닝 | `None` |
| `StanzaError::PipelineRequirement` | `E302` | 4계층 프로세서 선행 요구사항 미충족(사전순 `missing`), 중복 프로세서, 자기 의존 및 순환 의존 그래프 오류 | `None` |
| `StanzaError::Processor` | `E303` | 4계층 개별 프로세서 실행 도중 발생한 도메인 처리 오류 (`processor` 이름 포함) | `None` |
| `StanzaError::Tensor` | `E401` | 5계층 텐서 형상·자료형·인덱스 범위·스칼라 역전파·패리티 검증 실패 및 파라미터 저장소 락 포이즈닝 | `None` (외부 `candle` 에러 격리) |
| `StanzaError::Device` | `E402` | 5계층 실행 장치 해석 실패, 미지원·미활성 가속기 요청(`cuda`/`metal`) 및 장치 불일치 | `None` |
| `StanzaError::Checkpoint` | `E403` | 5계층 체크포인트 손상, 비허용 Pickle 전역 심볼, Zip Slip·심볼릭 링크·자원 상한 초과, raw pickle·TAR·비정상 레거시 스트림·`NaN`/`Inf` 가중치 및 `FoundationCache` 락 포이즈닝 차단 | `None` (외부 `safetensors`·`zip` 에러 격리) |
| `StanzaError::Layer` | `E404` | 5계층 레이어 구성 오류(잘못된 차원·`eps`·드롭아웃 `p`·초기화 범위) 및 입력 랭크·인덱스 제약 위반 | `None` |
| `StanzaError::Optimizer` | `E405` | 5계층 옵티마이저·클리핑·누적기·스케줄러 하이퍼파라미터 오류, 미지원 옵티마이저 이름, 비유한 기울기 및 상태 스키마 불일치 | `None` |
| `StanzaError::Model` | `E406` | 6계층 모델 구성·입력 검증·체크포인트 메타데이터 불일치·미지원 체크포인트 분기 오류 (`model` 이름 포함) | `None` |
| `StanzaError::QueryParse` | `E501` | 7계층 패턴·편집 DSL 구문 오류, 미지 속성·연산자·플래그, 미등록 간선명, 잘못된 정규식·미지원 PCRE/Java 확장 거부 (`engine`, 1-indexed `position: Option<usize>` 포함) | `None` (외부 `regex` 에러 격리) |
| `StanzaError::QueryExec` | `E502` | 7계층 매칭 `max_steps` 초과, Ssurgeon `max_iterations` 초과, Enhanced 그래프 부재 시 `@enhanced`/`Enhanced` 요청, `setRoots` 미존재 노드, `validate_after_edit` UD Level 2 검증 실패 (`engine` 포함) | `None` |

- **계층별 에러 코드 대역 (`DQ-20`, `DQ-42`, `DQ-46`, `DQ-62`, `DQ-75`, `DQ-101`, `DQ-135`, `DQ-171`)**: `E001`~`E099`(`infra`), `E100`~`E199`(`doc`: `E101`~`E104`), `E200`~`E299`(`resources`: `E201`~`E205` 완결), `E300`~`E399`(`pipeline`: `E301`~`E303` 완결), `E400`~`E499`(`nn`·`models`: `E401`~`E406` 완결), `E500`~`E599`(`query`: `E501`~`E502` 개통, `E510` 이후 `training`용 보존). 2계층 CoNLL-U 구조 검증기가 산출하는 다중 진단 리포트(`ValidationReport`)는 `stanza-doc` 전용 구조체로 유지하여 1계층 역류를 차단합니다(`DQ-39`).

### 4.2 `F-2`·`DQ-18` 시점 중립성 및 외부 의존성 격리 원칙

- 공개 함수와 메서드의 반환 타입은 항상 `stanza_infra::Result<T>`를 사용하며, `serde_json::Value`, `serde_json::Error`, `toml::de::Error`, `ureq::Error`, `zip::result::ZipError`, `candle_core::Error`, `candle_core::Tensor`, `safetensors::SafeTensorError`, `regex::Regex`, `regex::Error` 같은 외부 크레이트의 구체 타입과 에러를 공개 시그니처나 `StanzaError` 공개 필드에 직접 노출하지 않습니다(`DQ-11`, `DQ-21`, `DQ-61`, `DQ-62`, `DQ-64`, `DQ-101`, `DQ-102`, `DQ-171`, `DQ-172`).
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

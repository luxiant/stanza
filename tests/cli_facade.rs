//! Offline end-to-end integration tests for the optional `stanza-resf` CLI binary and `stanza_resf::cli`
//! facade (`DQ-240`~`DQ-250`).
//!
//! Exercises two complementary verification axes without network access or global process env mutation:
//! 1. In-process injectable [`CliContext`] / [`run_cli_with_context`] tests covering mock
//!    `ResourceTransport` (`download` default.zip, individual `.pt`, `alternate_md5` fallback,
//!    offline `E201`, `--format json`), `list-installed` (5-column table, `--lang` filter, JSON),
//!    pure env lookup injection (`STANZA_RESOURCES_DIR`, `DATA_ROOT`), and static `Send + Sync`
//!    assertions for all public `stanza_resf::cli` types.
//! 2. Compiled binary (`env!("CARGO_BIN_EXE_stanza-resf")`) subprocess tests covering `--help`/
//!    `--version`/all 9 subcommands, exit codes `0`/`1`/`2`/`3`, `--error-format json` (`DD:` 0),
//!    `stanza-resf run ... | stanza validate -` piping, `query` 6 engines, `eval` 9 subcommands,
//!    `train --print-default-config` + tiny synthetic corpus train -> resume -> `stanza-resf run --no-resources`
//!    vertical inference, and `convert` (ZIP `.pt` + malicious Pickle `E403` + `--continue-on-error`
//!    exit `1`) -> `manifest` (`alternate_md5` carry-over + layer-3 `ResourceManifest::validate()`).

// DD:DQ-240 — Verifies optional cli feature isolation and top-level stanza-resf binary entry point.
// DD:DQ-242 — Verifies deterministic CliExitCode (0/1/2/3) and DD-free text/json stderr diagnostics.
// DD:DQ-249 — Exercises both in-process CliContext mock injection and compiled binary offline E2E flows.

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use stanza_resf::cli::{
    CliContext, CliErrorFormat, CliExitCode, CliLogLevel, CliTracingSubscriber,
    run_cli_with_context,
};
use stanza_resf::resources::{
    ResourceManifest, ResourceTransport, TransferRequest, TransferResponse, md5_bytes,
};
use stanza_resf::{ComputeDevice, ENV_RESOURCES_DIR, Tensor};

static CLI_E2E_SEQ: AtomicUsize = AtomicUsize::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let seq = CLI_E2E_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "stanza-cli-e2e-{label}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn write(&self, rel: &str, content: &str) -> PathBuf {
        let p = self.path.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(&p, content).unwrap();
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[derive(Clone, Default)]
struct SharedBuffer(Arc<Mutex<Vec<u8>>>);

impl SharedBuffer {
    fn as_string(&self) -> String {
        String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
    }
}

impl Write for SharedBuffer {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

struct MockTransport {
    responses: BTreeMap<String, Vec<u8>>,
}

impl ResourceTransport for MockTransport {
    fn fetch_to_writer(
        &self,
        request: &TransferRequest,
        writer: &mut dyn Write,
    ) -> stanza_resf::Result<TransferResponse> {
        let data = self
            .responses
            .get(request.url())
            .ok_or_else(|| stanza_resf::StanzaError::resource(format!("404 {}", request.url())))?;
        writer
            .write_all(data)
            .map_err(|err| stanza_resf::StanzaError::io("mock transport write", None, err))?;
        Ok(TransferResponse::new(
            request.url(),
            200,
            data.len() as u64,
            Some(data.len() as u64),
        ))
    }
}

fn stanza_bin() -> &'static str {
    env!("CARGO_BIN_EXE_stanza-resf")
}

fn run_bin(args: &[&str], stdin_bytes: Option<&[u8]>) -> Output {
    let mut cmd = Command::new(stanza_bin());
    cmd.args(args).stdout(Stdio::piped()).stderr(Stdio::piped());
    if stdin_bytes.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    let mut child = cmd.spawn().expect("spawn stanza binary");
    if let Some(bytes) = stdin_bytes {
        let mut stdin = child.stdin.take().expect("take child stdin");
        stdin.write_all(bytes).expect("write child stdin");
    }
    child.wait_with_output().expect("wait for stanza binary")
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn build_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central_dir = Vec::new();
    for &(name, data) in entries {
        let local_offset = out.len() as u32;
        let crc = crc32_ieee(data);
        let size = data.len() as u32;
        let name_bytes = name.as_bytes();
        let name_len = name_bytes.len() as u16;
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(data);

        central_dir.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        central_dir.extend_from_slice(&20u16.to_le_bytes());
        central_dir.extend_from_slice(&20u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&crc.to_le_bytes());
        central_dir.extend_from_slice(&size.to_le_bytes());
        central_dir.extend_from_slice(&size.to_le_bytes());
        central_dir.extend_from_slice(&name_len.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u32.to_le_bytes());
        central_dir.extend_from_slice(&local_offset.to_le_bytes());
        central_dir.extend_from_slice(name_bytes);
    }
    let cd_offset = out.len() as u32;
    let cd_size = central_dir.len() as u32;
    let count = entries.len() as u16;
    out.extend_from_slice(&central_dir);
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

fn push_binunicode(buf: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    buf.push(b'X');
    buf.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(bytes);
}

fn push_int(buf: &mut Vec<u8>, v: i64) {
    if (0..=255).contains(&v) {
        buf.push(b'K');
        buf.push(v as u8);
    } else {
        buf.push(b'J');
        buf.extend_from_slice(&(v as i32).to_le_bytes());
    }
}

fn push_global(buf: &mut Vec<u8>, module: &str, name: &str) {
    buf.push(b'c');
    buf.extend_from_slice(module.as_bytes());
    buf.push(b'\n');
    buf.extend_from_slice(name.as_bytes());
    buf.push(b'\n');
}

fn write_synthetic_zip_pt(path: &Path, tensors: &BTreeMap<String, Tensor>) {
    let mut pkl = Vec::new();
    let mut storages = Vec::new();
    pkl.extend_from_slice(&[0x80, 0x02, b'}', b'(']);
    push_binunicode(&mut pkl, "model");
    pkl.extend_from_slice(b"}(");
    for (idx, (name, tensor)) in tensors.iter().enumerate() {
        push_binunicode(&mut pkl, name);
        let vals = tensor.to_vec_f32().unwrap();
        let dims = tensor.dims().to_vec();
        let mut strides = vec![1usize; dims.len()];
        for i in (0..dims.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * dims[i + 1];
        }
        let key = idx.to_string();
        push_global(&mut pkl, "torch._utils", "_rebuild_tensor_v2");
        pkl.push(b'(');
        pkl.push(b'(');
        push_binunicode(&mut pkl, "storage");
        push_global(&mut pkl, "torch", "FloatStorage");
        push_binunicode(&mut pkl, &key);
        push_binunicode(&mut pkl, "cpu");
        push_int(&mut pkl, vals.len() as i64);
        pkl.push(b't');
        pkl.push(b'Q');
        push_int(&mut pkl, 0);
        pkl.push(b'(');
        for &d in &dims {
            push_int(&mut pkl, d as i64);
        }
        pkl.push(b't');
        pkl.push(b'(');
        for &st in &strides {
            push_int(&mut pkl, st as i64);
        }
        pkl.push(b't');
        pkl.push(0x89);
        push_global(&mut pkl, "collections", "OrderedDict");
        pkl.push(b')');
        pkl.push(b'R');
        pkl.push(b't');
        pkl.push(b'R');
        storages.push((key, vals));
    }
    pkl.push(b'u');
    pkl.push(b'u');
    pkl.push(b'.');

    let mut storage_bytes = Vec::new();
    for (key, vals) in storages {
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        storage_bytes.push((format!("archive/data/{key}"), raw));
    }
    let mut entries: Vec<(&str, &[u8])> =
        vec![("archive/data.pkl", &pkl), ("archive/version", b"3\n")];
    for (name, bytes) in &storage_bytes {
        entries.push((name.as_str(), bytes.as_slice()));
    }
    let zip_bytes = build_stored_zip(&entries);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, zip_bytes).unwrap();
}

#[test]
fn cli_public_types_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<CliExitCode>();
    assert_send_sync::<CliErrorFormat>();
    assert_send_sync::<CliLogLevel>();
    assert_send_sync::<CliTracingSubscriber>();
    assert_send_sync::<CliContext>();
}

#[test]
fn in_process_mock_download_zip_alternate_md5_offline_e201_and_list_installed() {
    let dir = TempDir::new("mock-res");

    // Build default.zip for "en" and individual .pt with alternate_md5 for "fr"
    let tok_bytes = b"en-tokenize-payload".to_vec();
    let tok_md5 = md5_bytes(&tok_bytes);
    let zip_bytes = build_stored_zip(&[("tokenize/ewt.pt", &tok_bytes)]);
    let zip_md5 = md5_bytes(&zip_bytes);

    let fr_bytes = b"fr-tokenize-alt-payload".to_vec();
    let fr_alt_md5 = md5_bytes(&fr_bytes);

    let manifest_json = format!(
        r#"{{
  "url": "https://mock.stanza.local/models/{{lang}}/{{filename}}",
  "en": {{
    "lang_name": "English",
    "default_md5": "{zip_md5}",
    "tokenize": {{
      "ewt": {{ "md5": "{tok_md5}" }}
    }},
    "packages": {{
      "default": {{ "tokenize": "ewt" }}
    }},
    "default_processors": {{ "tokenize": "ewt" }}
  }},
  "fr": {{
    "lang_name": "French",
    "tokenize": {{
      "gsd": {{
        "md5": "00000000000000000000000000000000",
        "alternate_md5": "{fr_alt_md5}"
      }}
    }},
    "packages": {{
      "default": {{ "tokenize": "gsd" }}
    }},
    "default_processors": {{ "tokenize": "gsd" }}
  }}
}}"#
    );

    let mut responses = BTreeMap::new();
    responses.insert(
        "https://mock.stanza.local/resources/resources_1.15.0.json".to_string(),
        manifest_json.into_bytes(),
    );
    responses.insert(
        "https://mock.stanza.local/models/en/default.zip".to_string(),
        zip_bytes,
    );
    responses.insert(
        "https://mock.stanza.local/models/fr/tokenize/gsd.pt".to_string(),
        fr_bytes,
    );

    let transport = Arc::new(MockTransport { responses });
    let mut env_map = BTreeMap::new();
    env_map.insert(
        ENV_RESOURCES_DIR.to_string(),
        dir.path.display().to_string(),
    );
    env_map.insert(
        "DATA_ROOT".to_string(),
        dir.path.join("data").display().to_string(),
    );

    // 1. Offline mode before any download -> E201 (exit code 1)
    let out = SharedBuffer::default();
    let err = SharedBuffer::default();
    let mut ctx = CliContext::with_stdin_str("", Box::new(out.clone()), Box::new(err.clone()))
        .with_transport(transport.clone())
        .with_env_map(env_map.clone());
    let code = run_cli_with_context(
        [
            "stanza-resf",
            "--error-format",
            "json",
            "download",
            "en",
            "--download-method",
            "none",
        ],
        &mut ctx,
    );
    assert_eq!(code, CliExitCode::RuntimeError);
    let err_json: serde_json::Value = serde_json::from_str(&err.as_string()).unwrap();
    assert_eq!(err_json["code"], "E201");
    assert!(!err.as_string().contains("DD:"));

    // 2. Download default.zip for "en"
    let out = SharedBuffer::default();
    let err = SharedBuffer::default();
    let mut ctx = CliContext::with_stdin_str("", Box::new(out.clone()), Box::new(err.clone()))
        .with_transport(transport.clone())
        .with_env_map(env_map.clone());
    let code = run_cli_with_context(
        [
            "stanza-resf",
            "download",
            "en",
            "--resources-url",
            "https://mock.stanza.local/resources",
            "--format",
            "json",
        ],
        &mut ctx,
    );
    assert_eq!(code, CliExitCode::Success, "stderr={}", err.as_string());
    let rep: serde_json::Value = serde_json::from_str(&out.as_string()).unwrap();
    assert_eq!(rep["lang"], "en");
    assert!(!rep["extracted_files"].as_array().unwrap().is_empty());

    // 3. Download individual .pt for "fr" verifying alternate_md5 fallback
    let out = SharedBuffer::default();
    let err = SharedBuffer::default();
    let mut ctx = CliContext::with_stdin_str("", Box::new(out.clone()), Box::new(err.clone()))
        .with_transport(transport)
        .with_env_map(env_map.clone());
    let code = run_cli_with_context(
        [
            "stanza-resf",
            "download",
            "fr",
            "--processors",
            "tokenize",
            "--no-default-zip",
            "--no-mwt",
            "--no-pretrain",
            "--resources-url",
            "https://mock.stanza.local/resources",
            "--format",
            "json",
        ],
        &mut ctx,
    );
    assert_eq!(code, CliExitCode::Success, "stderr={}", err.as_string());

    // 4. list-installed: 5-column table, --lang filter, and JSON
    let out = SharedBuffer::default();
    let err = SharedBuffer::default();
    let mut ctx = CliContext::with_stdin_str("", Box::new(out.clone()), Box::new(err.clone()))
        .with_env_map(env_map.clone());
    let code = run_cli_with_context(["stanza-resf", "list-installed"], &mut ctx);
    assert_eq!(code, CliExitCode::Success, "stderr={}", err.as_string());
    let table = out.as_string();
    assert!(table.contains("en") && table.contains("fr"));
    assert!(table.contains("tokenize"));

    let out = SharedBuffer::default();
    let err = SharedBuffer::default();
    let mut ctx = CliContext::with_stdin_str("", Box::new(out.clone()), Box::new(err.clone()))
        .with_env_map(env_map);
    let code = run_cli_with_context(
        [
            "stanza-resf",
            "list-installed",
            "--lang",
            "fr",
            "--format",
            "json",
        ],
        &mut ctx,
    );
    assert_eq!(code, CliExitCode::Success, "stderr={}", err.as_string());
    let inv: serde_json::Value = serde_json::from_str(&out.as_string()).unwrap();
    assert!(inv["languages"]["fr"].is_object());
    assert!(inv["languages"]["en"].is_null());
}

#[test]
fn binary_help_version_all_9_subcommands_and_usage_error_json() {
    let out = run_bin(&["--help"], None);
    assert_eq!(out.status.code(), Some(0));
    let help = String::from_utf8(out.stdout).unwrap();
    for sub in [
        "download",
        "list-installed",
        "run",
        "query",
        "validate",
        "eval",
        "train",
        "convert",
        "manifest",
    ] {
        assert!(help.contains(sub), "top-level --help missing '{sub}'");
        let sub_help = run_bin(&[sub, "--help"], None);
        assert_eq!(
            sub_help.status.code(),
            Some(0),
            "subcommand '{sub} --help' failed"
        );
    }

    let ver = run_bin(&["--version"], None);
    assert_eq!(ver.status.code(), Some(0));
    assert!(
        String::from_utf8(ver.stdout)
            .unwrap()
            .contains("stanza-resf")
    );

    let bad = run_bin(&["--error-format", "json", "run", "--threads", "0"], None);
    assert_eq!(bad.status.code(), Some(2));
    assert!(bad.stdout.is_empty());
    let stderr_str = String::from_utf8(bad.stderr).unwrap();
    assert!(!stderr_str.contains("DD:"));
    let err_json: serde_json::Value = serde_json::from_str(&stderr_str).unwrap();
    assert_eq!(err_json["ok"], false);
    assert_eq!(err_json["code"], "USAGE");
}

#[test]
fn binary_run_pipe_to_validate_and_exit_codes_0_3_1() {
    let conllu_in = "# sent_id = 1\n# text = Cats run.\n1\tCats\t_\tNOUN\tNNS\t_\t2\tnsubj\t_\t_\n2\trun\t_\tVERB\tVBP\t_\t0\troot\t_\t_\n\n";

    // Pipe: stanza run ... -> stanza validate - --level 2
    let run_out = run_bin(
        &[
            "run",
            "--lang",
            "en",
            "--no-resources",
            "--processors",
            "tokenize=pretokenized,lemma=identity",
            "--input-format",
            "conllu",
            "--format",
            "conllu",
        ],
        Some(conllu_in.as_bytes()),
    );
    assert_eq!(
        run_out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&run_out.stderr)
    );
    assert!(run_out.stderr.is_empty());

    let val_out = run_bin(&["validate", "-", "--level", "2"], Some(&run_out.stdout));
    assert_eq!(
        val_out.status.code(),
        Some(0),
        "stdout={}\nstderr={}",
        String::from_utf8_lossy(&val_out.stdout),
        String::from_utf8_lossy(&val_out.stderr)
    );

    // Violation -> exit code 3
    let invalid_conllu = "# text = Bad\n1\tBad\tbad\tNOT_A_UPOS\t_\t_\t0\troot\t_\t_\n\n";
    let bad_val = run_bin(
        &["validate", "-", "--level", "2", "--format", "json"],
        Some(invalid_conllu.as_bytes()),
    );
    assert_eq!(bad_val.status.code(), Some(3));

    // Level 4 without metadata -> exit code 1 (E512)
    let missing_meta = run_bin(
        &["--error-format", "json", "validate", "-", "--level", "4"],
        Some(&run_out.stdout),
    );
    assert_eq!(missing_meta.status.code(), Some(1));
    let err_json: serde_json::Value =
        serde_json::from_str(&String::from_utf8(missing_meta.stderr).unwrap()).unwrap();
    assert_eq!(err_json["code"], "E512");
}

#[test]
fn binary_query_6_engines_and_eval_9_subcommands() {
    let dir = TempDir::new("query-eval-bin");
    let sample_conllu = "# sent_id = 1\n# text = Alice saw Bob and Carol.\n\
1\tAlice\tAlice\tPROPN\tNNP\t_\t2\tnsubj\t_\t_\n\
2\tsaw\tsee\tVERB\tVBD\t_\t0\troot\t_\t_\n\
3\tBob\tBob\tPROPN\tNNP\t_\t2\tobj\t_\t_\n\
4\tand\tand\tCCONJ\tCC\t_\t5\tcc\t_\t_\n\
5\tCarol\tCarol\tPROPN\tNNP\t_\t3\tconj\t_\t_\n\
6\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\t_\n\n";
    let ptb = "(ROOT (S (NP (DT The) (NN cat)) (VP (VBD sat))))\n";

    // Query 6 subcommands via real binary
    assert_eq!(
        run_bin(
            &["query", "tokensregex", "-p", "[{upos:PROPN}]"],
            Some(sample_conllu.as_bytes())
        )
        .status
        .code(),
        Some(0)
    );
    assert_eq!(
        run_bin(
            &[
                "query",
                "semgrex",
                "-p",
                "{upos:VERB} >nsubj {}=s",
                "--graph-mode",
                "basic"
            ],
            Some(sample_conllu.as_bytes())
        )
        .status
        .code(),
        Some(0)
    );
    assert_eq!(
        run_bin(
            &[
                "query",
                "ssurgeon",
                "-p",
                "{word:Alice}=a",
                "-e",
                "editNode -node a -upos NOUN"
            ],
            Some(sample_conllu.as_bytes())
        )
        .status
        .code(),
        Some(0)
    );
    assert_eq!(
        run_bin(&["query", "tregex", "-p", "NP < NN"], Some(ptb.as_bytes()))
            .status
            .code(),
        Some(0)
    );
    assert_eq!(
        run_bin(
            &["query", "tsurgeon", "-p", "NN=n", "--op", "relabel n NNS"],
            Some(ptb.as_bytes())
        )
        .status
        .code(),
        Some(0)
    );
    let enh = run_bin(
        &["query", "enhance", "--lang", "en", "--validate"],
        Some(sample_conllu.as_bytes()),
    );
    assert_eq!(enh.status.code(), Some(0));
    assert!(String::from_utf8(enh.stdout).unwrap().contains("conj:and"));

    // Eval 9 subcommands via real binary
    let conll_p = dir.write("s.conllu", sample_conllu);
    let ptb_p = dir.write("s.mrg", ptb);
    let ner_p = dir.write("s.ner", "B-PER\nE-PER\nO\n");
    let cls_p = dir.write("s.cls", "pos\nneg\n");
    let mwt_p = dir.write("s.mwt", "de le\n");
    let lem_p = dir.write("s.lem", "see\n");
    let ms_p = dir.write("s.ms", "cat+s\n");
    let coref_p = dir.write(
        "s.json",
        r#"[[[{"sentence":0,"start":0,"end":1,"is_empty":false},{"sentence":0,"start":2,"end":3,"is_empty":false}]]]"#,
    );

    let eval_cases: Vec<Vec<&str>> = vec![
        vec![
            "eval",
            "conll18",
            conll_p.to_str().unwrap(),
            conll_p.to_str().unwrap(),
            "--format",
            "json",
        ],
        vec![
            "eval",
            "evalb",
            ptb_p.to_str().unwrap(),
            ptb_p.to_str().unwrap(),
            "--stats",
        ],
        vec![
            "eval",
            "ner",
            ner_p.to_str().unwrap(),
            ner_p.to_str().unwrap(),
            "--input-format",
            "tags",
            "--by-token",
        ],
        vec![
            "eval",
            "classification",
            cls_p.to_str().unwrap(),
            cls_p.to_str().unwrap(),
            "--format",
            "json",
        ],
        vec![
            "eval",
            "mwt",
            mwt_p.to_str().unwrap(),
            mwt_p.to_str().unwrap(),
        ],
        vec![
            "eval",
            "lemma",
            lem_p.to_str().unwrap(),
            lem_p.to_str().unwrap(),
        ],
        vec![
            "eval",
            "morphseg",
            ms_p.to_str().unwrap(),
            ms_p.to_str().unwrap(),
        ],
        vec![
            "eval",
            "coref",
            coref_p.to_str().unwrap(),
            coref_p.to_str().unwrap(),
            "--format",
            "json",
        ],
        vec![
            "eval",
            "confusion",
            cls_p.to_str().unwrap(),
            cls_p.to_str().unwrap(),
            "--format",
            "json",
        ],
    ];
    for args in eval_cases {
        let res = run_bin(&args, None);
        assert_eq!(
            res.status.code(),
            Some(0),
            "eval args={args:?} stderr={}",
            String::from_utf8_lossy(&res.stderr)
        );
    }
}

#[test]
fn binary_train_resume_and_run_no_resources_vertical_e2e() {
    let dir = TempDir::new("train-resume-run");

    // 1. Verify --print-default-config toml & json
    let tmpl = run_bin(&["train", "pos", "--print-default-config", "toml"], None);
    assert_eq!(tmpl.status.code(), Some(0));
    assert!(
        String::from_utf8(tmpl.stdout)
            .unwrap()
            .contains("hidden_dim")
    );

    // 2. Write tiny POS CoNLL-U corpus and partial config (fast CPU dimensions)
    let corpus = "\
# sent_id = 1\n# text = The cat sleeps .\n\
1\tThe\tthe\tDET\tDT\tDefinite=Def\t2\tdet\t_\t_\n\
2\tcat\tcat\tNOUN\tNN\tNumber=Sing\t3\tnsubj\t_\t_\n\
3\tsleeps\tsleep\tVERB\tVBZ\tTense=Pres\t0\troot\t_\t_\n\
4\t.\t.\tPUNCT\t.\t_\t3\tpunct\t_\t_\n\n\
# sent_id = 2\n# text = A dog runs .\n\
1\tA\ta\tDET\tDT\tDefinite=Ind\t2\tdet\t_\t_\n\
2\tdog\tdog\tNOUN\tNN\tNumber=Sing\t3\tnsubj\t_\t_\n\
3\truns\trun\tVERB\tVBZ\tTense=Pres\t0\troot\t_\t_\n\
4\t.\t.\tPUNCT\t.\t_\t3\tpunct\t_\t_\n\n";
    let train_path = dir.write("train.conllu", corpus);
    let dev_path = dir.write("dev.conllu", corpus);
    let cfg_path = dir.write(
        "pos_tiny.toml",
        r#"
lang = "en"
word_emb_dim = 8
transformed_dim = 8
char = false
hidden_dim = 8
num_layers = 1
deep_biaff_hidden_dim = 8
composite_deep_biaff_hidden_dim = 8
tag_emb_dim = 4
batch_size = 2
[training]
max_epochs = 1
seed = 13
"#,
    );
    let out_dir = dir.path.join("pos_run");

    // 3. Initial training run (epoch 1)
    let tr1 = run_bin(
        &[
            "train",
            "pos",
            "--config",
            cfg_path.to_str().unwrap(),
            "--train",
            train_path.to_str().unwrap(),
            "--dev",
            dev_path.to_str().unwrap(),
            "--output-dir",
            out_dir.to_str().unwrap(),
            "--format",
            "json",
        ],
        None,
    );
    assert_eq!(
        tr1.status.code(),
        Some(0),
        "train1 stderr={}",
        String::from_utf8_lossy(&tr1.stderr)
    );

    // 4. Resume training to epoch 2 from saved checkpoint snapshot (`checkpoints/epoch_000001`)
    let resume_dir = out_dir.join("checkpoints").join("epoch_000001");
    assert!(resume_dir.join("training_state.json").exists());
    let tr2 = run_bin(
        &[
            "train",
            "pos",
            "--config",
            cfg_path.to_str().unwrap(),
            "--train",
            train_path.to_str().unwrap(),
            "--dev",
            dev_path.to_str().unwrap(),
            "--output-dir",
            out_dir.to_str().unwrap(),
            "--resume",
            resume_dir.to_str().unwrap(),
            "--epochs",
            "2",
            "--format",
            "json",
        ],
        None,
    );
    assert_eq!(
        tr2.status.code(),
        Some(0),
        "train2 stderr={}",
        String::from_utf8_lossy(&tr2.stderr)
    );
    let rep2: serde_json::Value =
        serde_json::from_str(&String::from_utf8(tr2.stdout).unwrap()).unwrap();
    let best_bundle = rep2["best_bundle_dir"].as_str().expect("best_bundle_dir");
    assert!(Path::new(best_bundle).exists());

    // 5. Immediately load trained best/ bundle into `stanza-resf run --no-resources`
    let pos_opt = format!("pos_model_path={best_bundle}");
    let inf = run_bin(
        &[
            "run",
            "--lang",
            "en",
            "--no-resources",
            "--processors",
            "tokenize=pretokenized,pos",
            "--input-format",
            "pretokenized",
            "--option",
            &pos_opt,
            "--format",
            "conllu",
        ],
        Some(b"The cat sleeps .\n"),
    );
    assert_eq!(
        inf.status.code(),
        Some(0),
        "run stderr={}",
        String::from_utf8_lossy(&inf.stderr)
    );
    let conllu_out = String::from_utf8(inf.stdout).unwrap();
    assert!(conllu_out.contains("1\tThe\t"));
    assert!(conllu_out.contains("2\tcat\t"));
}

#[test]
fn binary_convert_and_manifest_release_roundtrip() {
    let dir = TempDir::new("convert-manifest");
    let src_dir = dir.path.join("pt_models");
    let converted_dir = dir.path.join("st_models");

    // Create valid synthetic PyTorch ZIP .pt + malicious pickle .pt
    let dev = ComputeDevice::cpu();
    let mut tensors = BTreeMap::new();
    tensors.insert(
        "encoder.weight".to_string(),
        Tensor::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], [2, 2], &dev).unwrap(),
    );
    write_synthetic_zip_pt(&src_dir.join("en/tokenize/ewt.pt"), &tensors);
    let bad_dir = dir.path.join("pt_mixed");
    write_synthetic_zip_pt(&bad_dir.join("en/tokenize/ewt.pt"), &tensors);
    fs::write(
        bad_dir.join("en/tokenize/malicious.pt"),
        b"\x80\x02cos\nsystem\n.",
    )
    .unwrap();

    // 1. Clean batch convert -> exit code 0
    let conv_ok = run_bin(
        &[
            "convert",
            src_dir.to_str().unwrap(),
            converted_dir.to_str().unwrap(),
            "--format",
            "json",
        ],
        None,
    );
    assert_eq!(
        conv_ok.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&conv_ok.stderr)
    );
    let conv_rep: serde_json::Value =
        serde_json::from_str(&String::from_utf8(conv_ok.stdout).unwrap()).unwrap();
    assert_eq!(conv_rep["converted"].as_array().unwrap().len(), 1);
    assert!(
        converted_dir
            .join("en/tokenize/ewt/model.safetensors")
            .exists()
    );

    // 2. Mixed directory with --continue-on-error -> converts valid, blocks malicious E403, exits 1
    let mixed_out = dir.path.join("mixed_out");
    let conv_mixed = run_bin(
        &[
            "convert",
            bad_dir.to_str().unwrap(),
            mixed_out.to_str().unwrap(),
            "--continue-on-error",
            "--format",
            "json",
        ],
        None,
    );
    assert_eq!(conv_mixed.status.code(), Some(1));
    let mixed_rep: serde_json::Value =
        serde_json::from_str(&String::from_utf8(conv_mixed.stdout).unwrap()).unwrap();
    assert_eq!(mixed_rep["converted"].as_array().unwrap().len(), 1);
    assert_eq!(mixed_rep["failures"].as_array().unwrap().len(), 1);
    assert_eq!(mixed_rep["failures"][0]["error_code"], "E403");

    // 3. Build initial manifest -> modify artifact -> rebuild with --previous-manifest verifying alternate_md5 carry-over
    let spec_path = dir.write(
        "spec.toml",
        r#"
url = "https://release.stanza.local/models/{lang}/{filename}"
resources_version = "1.15.0"

[aliases]
english = "en"

[languages.en]
lang_name = "English"

[languages.en.packages.default]
tokenize = "ewt"

[languages.en.default_processors]
tokenize = "ewt"
"#,
    );
    let m1_path = dir.path.join("resources_v1.json");
    let m1_res = run_bin(
        &[
            "manifest",
            "--models-dir",
            converted_dir.to_str().unwrap(),
            "--spec",
            spec_path.to_str().unwrap(),
            "--output",
            m1_path.to_str().unwrap(),
            "--format",
            "json",
        ],
        None,
    );
    assert_eq!(
        m1_res.status.code(),
        Some(0),
        "m1 stderr={}",
        String::from_utf8_lossy(&m1_res.stderr)
    );
    let m1 = ResourceManifest::load_file(&m1_path).unwrap();
    assert!(m1.validate().is_ok());

    // Mutate bundle metadata slightly so MD5 changes, then carry alternate_md5 from v1
    fs::write(
        converted_dir.join("en/tokenize/ewt/extra_marker.txt"),
        "v2-change",
    )
    .unwrap();
    let m2_path = dir.path.join("resources_v2.json");
    let m2_res = run_bin(
        &[
            "manifest",
            "--models-dir",
            converted_dir.to_str().unwrap(),
            "--spec",
            spec_path.to_str().unwrap(),
            "--previous-manifest",
            m1_path.to_str().unwrap(),
            "--output",
            m2_path.to_str().unwrap(),
            "--format",
            "json",
        ],
        None,
    );
    assert_eq!(
        m2_res.status.code(),
        Some(0),
        "m2 stderr={}",
        String::from_utf8_lossy(&m2_res.stderr)
    );
    let m2_rep: serde_json::Value =
        serde_json::from_str(&String::from_utf8(m2_res.stdout).unwrap()).unwrap();
    assert_eq!(m2_rep["carried_alternate_md5_count"], 1);
    let m2 = ResourceManifest::load_file(&m2_path).unwrap();
    assert!(m2.validate().is_ok());
}

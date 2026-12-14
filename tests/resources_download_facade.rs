//! Offline end-to-end integration tests for the completed layer-3 download,
//! checksum, archive, transport, and pipeline-preparation facade surface.

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

use stanza_resf::resources::{
    HttpTransport, LanguageResources, ModelDependency, ModelEntry, PackageProcessors,
    ResourceTransport, TransferRequest, TransferResponse, download_with_transport,
    fetch_or_load_manifest, md5_bytes, prepare_pipeline_resources_with_transport,
};
use stanza_resf::{
    DownloadMethod, DownloadOptions, DownloadReport, ExtractOptions, ExtractReport, PackageSpec,
    ProcessorSpec, ProxyConfig, ResourceCache, ResourceConfig, ResourceManifest, ResourceRequest,
    Result, StanzaError, TransportConfig, download, download_with_options,
    prepare_pipeline_resources,
};

static E2E_SEQ: AtomicU64 = AtomicU64::new(0);

fn unique_test_dir(label: &str) -> PathBuf {
    let seq = E2E_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "stanza_resources_e2e_{}_{}_{}",
        std::process::id(),
        seq,
        label
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Pure-std Stored (uncompressed) ZIP archive builder so facade integration tests do not
/// depend on the third-party `zip` crate directly.
fn build_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    fn crc32(data: &[u8]) -> u32 {
        let mut crc: u32 = 0xffff_ffff;
        for &byte in data {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xedb8_8320 & mask);
            }
        }
        !crc
    }

    let mut out = Vec::new();
    let mut central = Vec::new();

    for &(name, data) in entries {
        let name_bytes = name.as_bytes();
        let offset = out.len() as u32;
        let checksum = crc32(data);
        let size = data.len() as u32;
        let name_len = name_bytes.len() as u16;

        // Local file header
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&0u16.to_le_bytes()); // method = stored
        out.extend_from_slice(&0u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0u16.to_le_bytes()); // mod date
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(data);

        // Central directory header
        central.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        central.extend_from_slice(&0x031eu16.to_le_bytes()); // version made by: Unix
        central.extend_from_slice(&20u16.to_le_bytes()); // version needed
        central.extend_from_slice(&0u16.to_le_bytes()); // flags
        central.extend_from_slice(&0u16.to_le_bytes()); // method = stored
        central.extend_from_slice(&0u16.to_le_bytes()); // mod time
        central.extend_from_slice(&0u16.to_le_bytes()); // mod date
        central.extend_from_slice(&checksum.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&name_len.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes()); // extra len
        central.extend_from_slice(&0u16.to_le_bytes()); // comment len
        central.extend_from_slice(&0u16.to_le_bytes()); // disk number
        central.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        central.extend_from_slice(&(0o100_644u32 << 16).to_le_bytes()); // external attrs (regular file)
        central.extend_from_slice(&offset.to_le_bytes());
        central.extend_from_slice(name_bytes);
    }

    let cd_offset = out.len() as u32;
    let cd_size = central.len() as u32;
    let entry_count = entries.len() as u16;
    out.extend_from_slice(&central);

    // End of central directory record
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // disk
    out.extend_from_slice(&0u16.to_le_bytes()); // start disk
    out.extend_from_slice(&entry_count.to_le_bytes());
    out.extend_from_slice(&entry_count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // comment len

    out
}

enum MockReply {
    Ok(Vec<u8>),
    Err(Option<u16>, String),
}

struct MockTransport {
    routes: Mutex<BTreeMap<String, VecDeque<MockReply>>>,
    calls: Mutex<Vec<String>>,
}

impl MockTransport {
    fn new() -> Self {
        Self {
            routes: Mutex::new(BTreeMap::new()),
            calls: Mutex::new(Vec::new()),
        }
    }

    fn push_ok(&self, url: &str, bytes: Vec<u8>) {
        self.routes
            .lock()
            .unwrap()
            .entry(url.to_owned())
            .or_default()
            .push_back(MockReply::Ok(bytes));
    }

    fn push_err(&self, url: &str, status: Option<u16>, msg: &str) {
        self.routes
            .lock()
            .unwrap()
            .entry(url.to_owned())
            .or_default()
            .push_back(MockReply::Err(status, msg.to_owned()));
    }

    fn calls_for(&self, url: &str) -> usize {
        self.calls
            .lock()
            .unwrap()
            .iter()
            .filter(|u| u.as_str() == url)
            .count()
    }

    fn total_calls(&self) -> usize {
        self.calls.lock().unwrap().len()
    }
}

impl ResourceTransport for MockTransport {
    fn fetch_to_writer(
        &self,
        request: &TransferRequest,
        writer: &mut dyn Write,
    ) -> Result<TransferResponse> {
        self.calls.lock().unwrap().push(request.url().to_owned());
        let reply = self
            .routes
            .lock()
            .unwrap()
            .get_mut(request.url())
            .and_then(VecDeque::pop_front);

        match reply {
            Some(MockReply::Ok(bytes)) => {
                writer
                    .write_all(&bytes)
                    .map_err(|e| StanzaError::io("write mock payload", None, e))?;
                Ok(TransferResponse::new(
                    request.url(),
                    200,
                    bytes.len() as u64,
                    Some(bytes.len() as u64),
                ))
            }
            Some(MockReply::Err(status, msg)) => Err(StanzaError::network(status, msg)),
            None => Err(StanzaError::network(
                Some(404),
                format!("unmocked URL '{}'", request.url()),
            )),
        }
    }
}

struct Fixture {
    manifest_json: String,
    zip_bytes: Vec<u8>,
    tok_bytes: Vec<u8>,
    pos_bytes: Vec<u8>,
    pos_alt_bytes: Vec<u8>,
    pretrain_bytes: Vec<u8>,
}

fn build_fixture() -> Fixture {
    let tok_bytes = b"facade-tok-ewt".to_vec();
    let pos_bytes = b"facade-pos-ewt-new".to_vec();
    let pos_alt_bytes = b"facade-pos-ewt-old".to_vec();
    let pretrain_bytes = b"facade-pretrain-conll17".to_vec();
    let zip_bytes = build_stored_zip(&[
        ("tokenize/ewt.pt", &tok_bytes),
        ("pos/ewt.pt", &pos_bytes),
        ("pretrain/conll17.pt", &pretrain_bytes),
    ]);

    let lang = LanguageResources::new()
        .with_lang_name("English")
        .with_default_md5(md5_bytes(&zip_bytes))
        .with_package(
            "default",
            PackageProcessors::new()
                .with_processor("tokenize", "ewt")
                .with_processor("pos", "ewt"),
        )
        .with_model("tokenize", "ewt", ModelEntry::new(md5_bytes(&tok_bytes)))
        .with_model(
            "pos",
            "ewt",
            ModelEntry::new(md5_bytes(&pos_bytes))
                .with_alternate_md5(md5_bytes(&pos_alt_bytes))
                .with_dependencies(vec![ModelDependency::new("pretrain", "conll17")]),
        )
        .with_model(
            "pretrain",
            "conll17",
            ModelEntry::new(md5_bytes(&pretrain_bytes)),
        );

    let manifest =
        ResourceManifest::new("https://mock.stanza.test/{resources_version}/{lang}/{filename}")
            .unwrap()
            .with_language("en", lang);

    Fixture {
        manifest_json: manifest.to_json_string_pretty().unwrap(),
        zip_bytes,
        tok_bytes,
        pos_bytes,
        pos_alt_bytes,
        pretrain_bytes,
    }
}

#[test]
fn facade_reexports_all_layer3_download_symbols() {
    let _fn_download: fn(&str) -> Result<DownloadReport> = download;
    let _fn_download_opts: fn(&DownloadOptions) -> Result<DownloadReport> = download_with_options;
    let _fn_prepare: fn(
        &ResourceRequest,
        &ResourceConfig,
        &TransportConfig,
    ) -> Result<stanza_resf::ResolvedPipelineResources> = prepare_pipeline_resources;

    let _proxy = ProxyConfig::new().with_use_env_proxies(false);
    let _transport_cfg = TransportConfig::new().with_proxy(_proxy);
    let _extract_opts = ExtractOptions::new().with_overwrite(true);
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<DownloadOptions>();
    assert_send_sync::<DownloadReport>();
    assert_send_sync::<ProxyConfig>();
    assert_send_sync::<TransportConfig>();
    assert_send_sync::<ExtractOptions>();
    assert_send_sync::<ExtractReport>();
}

#[test]
fn scenario_1_manifest_refresh_reuse_and_offline_e201() {
    let root = unique_test_dir("manifest_modes");
    let fix = build_fixture();
    let cfg = ResourceConfig::new(&root)
        .with_resources_url("https://mock.stanza.test/resources")
        .with_resources_version("1.15.0");
    let cache = ResourceCache::new(&root);
    let tcfg = TransportConfig::new();
    let transport = MockTransport::new();
    let manifest_url = cfg.resolve_resources_json_url().unwrap();

    // DownloadMethod::None with missing local manifest fails with E201 and 0 network calls.
    let err =
        fetch_or_load_manifest(&cfg, &cache, DownloadMethod::None, &tcfg, &transport).unwrap_err();
    assert_eq!(err.code(), "E201");
    assert_eq!(transport.total_calls(), 0);

    // DownloadResources fetches, validates, and atomically writes resources.json.
    transport.push_ok(&manifest_url, fix.manifest_json.into_bytes());
    let (manifest, fetched) = fetch_or_load_manifest(
        &cfg,
        &cache,
        DownloadMethod::DownloadResources,
        &tcfg,
        &transport,
    )
    .unwrap();
    assert!(fetched);
    assert_eq!(manifest.available_languages(), vec!["en"]);
    assert!(cache.has_manifest());

    // ReuseResources reuses local manifest with 0 additional network calls.
    let (_manifest2, fetched2) = fetch_or_load_manifest(
        &cfg,
        &cache,
        DownloadMethod::ReuseResources,
        &tcfg,
        &transport,
    )
    .unwrap();
    assert!(!fetched2);
    assert_eq!(transport.total_calls(), 1);

    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn scenario_2_default_zip_download_md5_safe_extract_and_preserve() {
    let root = unique_test_dir("default_zip");
    let fix = build_fixture();
    let transport = MockTransport::new();
    transport.push_ok(
        "https://mock.stanza.test/resources/resources_1.15.0.json",
        fix.manifest_json.into_bytes(),
    );
    transport.push_ok(
        "https://mock.stanza.test/1.15.0/en/default.zip",
        fix.zip_bytes,
    );

    let opts = DownloadOptions::new("en")
        .with_model_dir(&root)
        .with_resources_url("https://mock.stanza.test/resources")
        .with_resources_version("1.15.0");

    let report = download_with_transport(&opts, &transport).unwrap();
    assert_eq!(report.lang(), "en");
    assert!(report.manifest_fetched());
    assert_eq!(report.extracted_files().len(), 3);
    assert!(root.join("en/default.zip").exists());
    assert_eq!(
        fs::read(root.join("en/tokenize/ewt.pt")).unwrap(),
        fix.tok_bytes
    );
    assert_eq!(fs::read(root.join("en/pos/ewt.pt")).unwrap(), fix.pos_bytes);
    assert_eq!(
        fs::read(root.join("en/pretrain/conll17.pt")).unwrap(),
        fix.pretrain_bytes
    );

    // ReuseResources skips both remote transfer and re-extraction when archive & models are valid.
    let reuse = opts.with_download_method(DownloadMethod::ReuseResources);
    let reuse_report = download_with_transport(&reuse, &transport).unwrap();
    assert!(reuse_report.artifacts()[0].reused_cache());
    assert!(reuse_report.extracted_files().is_empty());
    assert_eq!(transport.total_calls(), 2);

    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn scenario_3_individual_pt_dependencies_and_alternate_md5_fallback() {
    let root = unique_test_dir("individual_alt_md5");
    let fix = build_fixture();
    let transport = MockTransport::new();
    transport.push_ok(
        "https://mock.stanza.test/resources/resources_1.15.0.json",
        fix.manifest_json.into_bytes(),
    );
    // Serve alternate_md5 payload for pos/ewt.pt and primary payload for pretrain/conll17.pt.
    transport.push_ok(
        "https://mock.stanza.test/1.15.0/en/pos/ewt.pt",
        fix.pos_alt_bytes.clone(),
    );
    transport.push_ok(
        "https://mock.stanza.test/1.15.0/en/pretrain/conll17.pt",
        fix.pretrain_bytes.clone(),
    );

    let opts = DownloadOptions::new("en")
        .with_model_dir(&root)
        .with_resources_url("https://mock.stanza.test/resources")
        .with_resources_version("1.15.0")
        .with_package(PackageSpec::None)
        .with_processors(ProcessorSpec::from_comma_separated("pos").unwrap());

    let report = download_with_transport(&opts, &transport).unwrap();
    assert_eq!(report.artifacts().len(), 2);
    assert_eq!(
        fs::read(root.join("en/pos/ewt.pt")).unwrap(),
        fix.pos_alt_bytes
    );
    assert_eq!(
        fs::read(root.join("en/pretrain/conll17.pt")).unwrap(),
        fix.pretrain_bytes
    );

    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn scenario_4_corrupt_cache_online_recovery_vs_offline_e204() {
    let root = unique_test_dir("corrupt_cache");
    let fix = build_fixture();
    let cache = ResourceCache::new(&root);
    fs::create_dir_all(root.join("en/tokenize")).unwrap();
    fs::write(cache.resources_json_path(), &fix.manifest_json).unwrap();
    fs::write(root.join("en/tokenize/ewt.pt"), b"corrupted-bytes").unwrap();

    let opts = DownloadOptions::new("en")
        .with_model_dir(&root)
        .with_resources_url("https://mock.stanza.test/resources")
        .with_resources_version("1.15.0")
        .with_package(PackageSpec::None)
        .with_processors(ProcessorSpec::from_comma_separated("tokenize").unwrap());

    // Offline DownloadMethod::None returns E204 immediately via download_with_options without HTTP.
    let offline_opts = opts.clone().with_download_method(DownloadMethod::None);
    let err = download_with_options(&offline_opts).unwrap_err();
    assert_eq!(err.code(), "E204");

    // Online ReuseResources repairs corrupted local model file by re-downloading.
    let transport = MockTransport::new();
    transport.push_ok(
        "https://mock.stanza.test/1.15.0/en/tokenize/ewt.pt",
        fix.tok_bytes.clone(),
    );
    let online_opts = opts.with_download_method(DownloadMethod::ReuseResources);
    let repaired = download_with_transport(&online_opts, &transport).unwrap();
    assert!(!repaired.artifacts()[0].reused_cache());
    assert_eq!(
        fs::read(root.join("en/tokenize/ewt.pt")).unwrap(),
        fix.tok_bytes
    );

    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn scenario_5_http_404_fails_fast_and_transient_503_retries_to_success() {
    let root = unique_test_dir("retry_404_503");
    let fix = build_fixture();
    let cache = ResourceCache::new(&root);
    fs::write(cache.resources_json_path(), &fix.manifest_json).unwrap();

    let tok_url = "https://mock.stanza.test/1.15.0/en/tokenize/ewt.pt";
    let opts = DownloadOptions::new("en")
        .with_model_dir(&root)
        .with_resources_url("https://mock.stanza.test/resources")
        .with_resources_version("1.15.0")
        .with_download_method(DownloadMethod::ReuseResources)
        .with_package(PackageSpec::None)
        .with_processors(ProcessorSpec::from_comma_separated("tokenize").unwrap());

    // HTTP 404 fails immediately without retrying.
    let transport_404 = MockTransport::new();
    transport_404.push_err(tok_url, Some(404), "model missing");
    transport_404.push_ok(tok_url, fix.tok_bytes.clone());
    let err = download_with_transport(&opts, &transport_404).unwrap_err();
    assert_eq!(err.code(), "E203");
    assert_eq!(transport_404.calls_for(tok_url), 1);

    // Transient HTTP 503 retries and succeeds on the second attempt.
    let transport_503 = MockTransport::new();
    transport_503.push_err(tok_url, Some(503), "temporary overload");
    transport_503.push_ok(tok_url, fix.tok_bytes.clone());
    let report = download_with_transport(&opts, &transport_503).unwrap();
    assert_eq!(transport_503.calls_for(tok_url), 2);
    assert_eq!(report.total_downloaded_bytes(), fix.tok_bytes.len() as u64);

    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn scenario_6_content_length_truncation_reports_e203() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            if line == "\r\n" || line.is_empty() {
                break;
            }
        }
        let resp = "HTTP/1.1 200 OK\r\nContent-Length: 500\r\nConnection: close\r\n\r\npartial";
        stream.write_all(resp.as_bytes()).unwrap();
    });

    let cfg = TransportConfig::new()
        .with_proxy(ProxyConfig::new().with_use_env_proxies(false))
        .with_use_env_hf_token(false);
    let transport = HttpTransport::new_with_env(cfg, |_| None).unwrap();

    let err = transport
        .fetch_bytes(&TransferRequest::new(format!("http://{addr}/model.pt")))
        .unwrap_err();
    assert_eq!(err.code(), "E203");

    server.join().unwrap();
}

#[test]
fn scenario_7_zip_slip_archive_is_blocked_with_e205_before_any_extraction() {
    let root = unique_test_dir("zip_slip");
    let malicious_zip = build_stored_zip(&[
        ("tokenize/ewt.pt", b"benign"),
        ("../escape.pt", b"malicious"),
    ]);

    let lang = LanguageResources::new()
        .with_lang_name("English")
        .with_default_md5(md5_bytes(&malicious_zip))
        .with_package(
            "default",
            PackageProcessors::new().with_processor("tokenize", "ewt"),
        )
        .with_model("tokenize", "ewt", ModelEntry::new(md5_bytes(b"benign")));
    let manifest =
        ResourceManifest::new("https://mock.stanza.test/{resources_version}/{lang}/{filename}")
            .unwrap()
            .with_language("en", lang);

    let transport = MockTransport::new();
    transport.push_ok(
        "https://mock.stanza.test/resources/resources_1.15.0.json",
        manifest.to_json_string_pretty().unwrap().into_bytes(),
    );
    transport.push_ok(
        "https://mock.stanza.test/1.15.0/en/default.zip",
        malicious_zip,
    );

    let opts = DownloadOptions::new("en")
        .with_model_dir(&root)
        .with_resources_url("https://mock.stanza.test/resources")
        .with_resources_version("1.15.0");

    let err = download_with_transport(&opts, &transport).unwrap_err();
    assert_eq!(err.code(), "E205");
    assert!(!root.join("escape.pt").exists());
    assert!(!root.join("en/tokenize/ewt.pt").exists());

    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn scenario_8_prepare_pipeline_resources_with_transport_e2e() {
    let root = unique_test_dir("prepare_pipeline");
    let fix = build_fixture();
    let config = ResourceConfig::new(&root)
        .with_resources_url("https://mock.stanza.test/resources")
        .with_resources_version("1.15.0");
    let tcfg = TransportConfig::new();
    let transport = MockTransport::new();
    transport.push_ok(
        "https://mock.stanza.test/resources/resources_1.15.0.json",
        fix.manifest_json.into_bytes(),
    );
    transport.push_ok(
        "https://mock.stanza.test/1.15.0/en/tokenize/ewt.pt",
        fix.tok_bytes,
    );
    transport.push_ok(
        "https://mock.stanza.test/1.15.0/en/pos/ewt.pt",
        fix.pos_bytes,
    );
    transport.push_ok(
        "https://mock.stanza.test/1.15.0/en/pretrain/conll17.pt",
        fix.pretrain_bytes,
    );

    let req = ResourceRequest::new("en").with_download_method(DownloadMethod::DownloadResources);
    let resolved =
        prepare_pipeline_resources_with_transport(&req, &config, &tcfg, &transport).unwrap();
    assert_eq!(resolved.lang(), "en");
    assert!(resolved.missing_models().is_empty());
    assert_eq!(resolved.processor_order(), &["tokenize", "pos"]);
    assert_eq!(resolved.dependencies().len(), 1);
    assert!(!root.join("en/default.zip").exists());

    // Offline verification via top-level facade prepare_pipeline_resources passes with 0 HTTP calls.
    let offline_req = ResourceRequest::new("en").with_download_method(DownloadMethod::None);
    let offline_resolved = prepare_pipeline_resources(&offline_req, &config, &tcfg).unwrap();
    assert!(offline_resolved.missing_models().is_empty());

    fs::remove_dir_all(&root).unwrap();
}
